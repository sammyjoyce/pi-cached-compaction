import assert from "node:assert/strict";
import test from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { fauxAssistantMessage, normalizeContext, type Model } from "@earendil-works/pi-ai";
import { streamSimple } from "@earendil-works/pi-ai/api/anthropic-messages";
import { convertToLlm, type SessionEntry } from "@earendil-works/pi-coding-agent";
import { boundedSummary, checkpointSummary, isPlainObject, keptStart, summaryPayload, trailingMessages, withKimiLongCache, withoutHiddenDeclarations, withSharedPrefixCache, type Payload } from "../cached-request.ts";

const user = (text: string, timestamp: number) => ({ role: "user", content: text, timestamp }) as AgentMessage;
const userBlocks = (text: string, timestamp: number) => ({ role: "user", content: [{ type: "text", text }], timestamp }) as AgentMessage;
const entry = (id: string, message: AgentMessage) => ({ type: "message", id, parentId: null, timestamp: "", message }) as SessionEntry;
const none = new Set<string>();
const reason = (result: ReturnType<typeof summaryPayload>) => ("reason" in result ? result.reason : undefined);
const declares = (...names: string[]) => names.map((name) => ({ name, description: `${name} tool`, parameters: { type: "object", properties: {} } }));

const anthropicModel: Model<"anthropic-messages"> = {
	id: "claude-haiku-5-5",
	name: "Claude Haiku 5.5",
	api: "anthropic-messages",
	provider: "anthropic",
	baseUrl: "http://127.0.0.1:9",
	reasoning: false,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 200_000,
	maxTokens: 8_192,
	compat: { supportsMidConvoSystemMessages: true, supportsMidConvoToolChanges: true },
};

async function anthropicPayload(messages: AgentMessage[]): Promise<Payload> {
	let payload: unknown;
	const stopBeforeSending = (params: unknown) => {
		payload = params;
		throw new Error("stop before sending");
	};
	await streamSimple(anthropicModel, normalizeContext({ messages: convertToLlm(messages) }), { apiKey: "test", onPayload: stopBeforeSending }).result();
	assert.ok(isPlainObject(payload));
	return payload;
}

test("a summary request that only appends turns and moves the cache breakpoint is sent as Pi built it", () => {
	const captured = {
		model: "m",
		system: [{ type: "text", text: "sys", cache_control: { type: "ephemeral" } }],
		max_tokens: 100,
		messages: [
			{ role: "user", content: [{ type: "text", text: "hi", cache_control: { type: "ephemeral" } }] },
			{ role: "system", content: [], output_config: { effort: "high" } },
		],
	};
	const rebuilt = {
		...captured,
		max_tokens: 90,
		messages: [
			{ role: "user", content: [{ type: "text", text: "hi" }] },
			{ role: "assistant", content: [{ type: "text", text: "hello" }] },
			{ role: "user", content: [{ type: "text", text: "summarize", cache_control: { type: "ephemeral" } }] },
		],
	};
	assert.deepEqual(summaryPayload(rebuilt, { payload: captured, key: "messages" }, undefined, none), { payload: rebuilt, sharedPrefix: false });
});

test("a changed message or request field is reported with the text around the change, and nothing is sent", () => {
	const prefix = { payload: { model: "m", messages: [{ role: "user", content: "hi" }] }, key: "messages" };
	assert.deepEqual(
		summaryPayload({ model: "m", messages: [{ role: "user", content: "edited" }, { role: "user", content: "x" }] }, prefix, undefined, none),
		{ reason: "message 0 differs", captured: '{"role":"user","content":"hi"}', rebuilt: '{"role":"user","content":"edited"}', sharedPrefix: false },
	);
	assert.deepEqual(
		summaryPayload({ model: "other", messages: [...prefix.payload.messages, { role: "user", content: "x" }] }, prefix, undefined, none),
		{ reason: 'request field "model" differs', captured: '"m"', rebuilt: '"other"', sharedPrefix: false },
	);
	assert.deepEqual(summaryPayload("not a payload", prefix, undefined, none), { reason: "the provider payload is not an object", sharedPrefix: false });
});

test("tool declarations Pi left out of the agent's request are left out of the summary request, which otherwise reports a changed \"tools\" field", async () => {
	const conversation = (head: object, toolChange: object) =>
		[
			{ role: "system", content: "You are Pi.", ...head, timestamp: 1 },
			userBlocks("hi", 2),
			{ role: "system", content: "", ...toolChange, timestamp: 3 },
			userBlocks("more", 4),
			fauxAssistantMessage("ok", { timestamp: 5 }),
			userBlocks("again", 6),
		] as AgentMessage[];
	const sentByPi = conversation({ toolsAdded: declares("read") }, {});
	const shownToExtensions = conversation(
		{ toolsAdded: declares("read", "web_search") },
		{ toolsAdded: declares("fetch_content"), toolsRemoved: declares("web_search") },
	);
	const prefix = { payload: await anthropicPayload(sentByPi), key: "messages" };
	const rebuilt = await anthropicPayload([...shownToExtensions, userBlocks("summarize", 7)]);
	assert.equal(reason(summaryPayload(rebuilt, prefix, undefined, none)), 'request field "tools" differs');

	const asSent = withoutHiddenDeclarations(shownToExtensions, new Set(["web_search", "fetch_content"]));
	const summary = await anthropicPayload([...asSent, userBlocks("summarize", 7)]);
	assert.deepEqual(summaryPayload(summary, prefix, undefined, none), { payload: summary, sharedPrefix: false });
});

test("a mid-run tool change is replayed once if Pi sent it and never if Pi hid it", async () => {
	const head: AgentMessage = { role: "system", content: "You are Pi.", toolsAdded: declares("read"), timestamp: 1 };
	const prompt = userBlocks("go", 2);
	const change: AgentMessage = { role: "system", content: "", toolsAdded: declares("search"), timestamp: 3 };
	const reply = fauxAssistantMessage("done", { timestamp: 4 });
	const instruction = userBlocks("summarize", 5);
	const transcript = [head, prompt, change];
	const trailing = trailingMessages([entry("p", prompt), entry("c", change), entry("r", reply)], transcript);
	assert.ok("messages" in trailing);
	const rebuilt = await anthropicPayload([...transcript, ...trailing.messages, instruction]);
	for (const sent of [[head, prompt], transcript]) {
		const prefix = { payload: await anthropicPayload(sent), key: "messages" };
		const expected = await anthropicPayload([...sent, reply, instruction]);
		assert.deepEqual(summaryPayload(rebuilt, prefix, undefined, none), { payload: expected, sharedPrefix: false });
	}
	assert.deepEqual(trailing.messages, [reply]);
});

test("summary-only tool changes cannot introduce declarations outside the checked prefix", () => {
	const prompt = { role: "user", content: "go" };
	const reply = { role: "assistant", content: "done" };
	const instruction = { role: "user", content: "summarize" };
	const prefix = { payload: { messages: [prompt] }, key: "messages" };
	const text = { type: "text", text: "Keep the notes." };
	const removal = { type: "tool_removal", tool: { name: "search" } };
	const rebuilt = { messages: [prompt, { role: "system", content: [text, removal] }, reply, instruction] };
	const expected = { messages: [prompt, { role: "system", content: [text] }, reply, instruction] };
	assert.deepEqual(summaryPayload(rebuilt, prefix, undefined, none), { payload: expected, sharedPrefix: false });

	const input = { payload: { input: [prompt] }, key: "input" };
	for (const type of ["additional_tools", "tool_search_output"]) {
		const update = { type, tools: declares("search") };
		assert.ok("reason" in summaryPayload({ input: [prompt, update, reply, instruction] }, input, undefined, none));
	}
});

test("a tool update at the end of the cached request is not a movable effort marker", () => {
	const prompt = { role: "user", content: "go" };
	const visible = { role: "system", content: [{ type: "tool_addition", tool: { name: "read" } }] };
	const prefix = { payload: { messages: [prompt, visible] }, key: "messages" };
	const rebuilt = { messages: [prompt, { role: "assistant", content: "done" }, { role: "user", content: "summarize" }] };
	assert.equal(reason(summaryPayload(rebuilt, prefix, undefined, none)), "message 1 differs");
});

test("trailing messages are the branch entries after the captured transcript", () => {
	const prompt = user("fix the bug", 1);
	const reply = { role: "assistant", content: [{ type: "text", text: "done" }], timestamp: 2 } as AgentMessage;
	const entries = [
		entry("a", prompt),
		{ type: "label", id: "l", parentId: "a", timestamp: "", targetId: "a", label: "x" } as SessionEntry,
		entry("b", reply),
	];
	assert.deepEqual(trailingMessages(entries, [prompt]), { messages: [reply] });
});

test("extension messages after the captured request are trailing, and one that ended it is found by its content and stamp", () => {
	const notice = (id: string, text: string, at: string) =>
		({ type: "custom_message", id, parentId: null, timestamp: at, customType: "subagent-notify", content: text, display: true }) as SessionEntry;
	const reply = { role: "assistant", content: [{ type: "text", text: "noted" }], timestamp: Date.parse("2026-10-21T10:00:06.000Z") } as AgentMessage;
	const entries = [entry("u", user("go", 1)), notice("c1", "run done", "2026-10-21T10:00:05.000Z"), entry("a", reply), notice("c2", "run done", "2026-10-21T10:00:09.000Z")];
	const sent = { role: "custom", customType: "subagent-notify", content: "run done", display: true, timestamp: Date.parse("2026-10-21T10:00:04.000Z") } as AgentMessage;
	const result = trailingMessages(entries, [user("go", 1), sent]);
	assert.ok("messages" in result, JSON.stringify(result));
	assert.deepEqual(result.messages.map((message) => message.role), ["assistant", "custom"]);
});

test("fields an earlier extension added to the agent's request are sent with the summary request", () => {
	const captured = { model: "gpt", service_tier: "priority", input: [{ role: "user", content: "hi" }] };
	const input = [...captured.input, { role: "user", content: "summarize" }];
	assert.deepEqual(summaryPayload({ model: "gpt", input }, { payload: captured, key: "input" }, undefined, none), {
		payload: { model: "gpt", service_tier: "priority", input },
		sharedPrefix: false,
	});
});

test("a GPT summary request gets the project's 12-hour prefix before it is compared with the agent's request", () => {
	const options = { ttl: "30m" };
	const turn = { role: "user", content: [{ type: "input_text", text: "fix the bug" }] };
	const summarize = { role: "user", content: [{ type: "input_text", text: "summarize" }] };
	const developer = { role: "developer", content: [{ type: "input_text", text: "You are Pi.", prompt_cache_breakpoint: { mode: "explicit", ttl: "12h" } }] };
	const captured = { model: "gpt-6-luna", prompt_cache_key: "pi-project", prompt_cache_options: options, input: [developer, turn] };
	const rebuilt = { model: "gpt-6-luna", prompt_cache_key: "session-1", prompt_cache_options: options, input: [{ role: "developer", content: "You are Pi." }, turn, summarize] };
	const prefix = { payload: captured, key: "input" };
	assert.deepEqual(summaryPayload(rebuilt, prefix, "pi-project", none), {
		payload: { ...captured, input: [developer, turn, summarize] },
		sharedPrefix: true,
	});
	assert.equal(reason(summaryPayload(rebuilt, prefix, undefined, none)), 'request field "prompt_cache_key" differs');
	const edited = { ...rebuilt, input: [{ role: "developer", content: "You are Pi, edited." }, turn, summarize] };
	assert.equal(summaryPayload(edited, prefix, "pi-project", none).sharedPrefix, true);
});

test("the kept start is the first kept message the request carries, with tool calls quoted and repeats counted from the end", () => {
	const call = (timestamp: number) =>
		({ role: "assistant", content: [{ type: "thinking", thinking: "..." }, { type: "toolCall", id: `t${timestamp}`, name: "bash", arguments: { command: "ls" } }], timestamp }) as AgentMessage;
	const entries = [
		{ type: "thinking_level_change", id: "k", parentId: null, timestamp: "", thinkingLevel: "high" } as SessionEntry,
		{ ...entry("a1", call(1)), parentId: "k" } as SessionEntry,
		{ ...entry("a2", call(2)), parentId: "a1" } as SessionEntry,
	];
	assert.deepEqual(keptStart(entries, "k", [user("start", 0), call(1), call(2)]), { text: '[tool call: bash {"command":"ls"}]', fromEnd: 2, count: 2 });
	const hidden = { role: "bashExecution", command: "git status", output: "", exitCode: 0, cancelled: false, truncated: false, excludeFromContext: true, timestamp: 4 } as AgentMessage;
	const afterHidden = [entry("b", hidden), { ...entry("n", user("next", 5)), parentId: "b" } as SessionEntry];
	assert.deepEqual(keptStart(afterHidden, "b", [hidden, user("next", 5)]), { text: "next", fromEnd: 1, count: 1 });
	const thinkingOnly = { role: "assistant", content: [{ type: "thinking", thinking: "..." }], timestamp: 3 } as AgentMessage;
	assert.equal(keptStart([entry("a3", thinkingOnly)], "a3", [thinkingOnly]), undefined);
});

test("a field the provider keeps out of the cached prefix may differ only when named", () => {
	const captured = { model: "gpt", tool_choice: "auto", input: [{ role: "user", content: "hi" }] };
	const rebuilt = { ...captured, tool_choice: "none", input: [...captured.input, { role: "user", content: "summarize" }] };
	const toolChoice = new Set(["tool_choice"]);
	assert.equal(reason(summaryPayload(rebuilt, { payload: captured, key: "input" }, undefined, none)), 'request field "tool_choice" differs');
	assert.deepEqual(summaryPayload(rebuilt, { payload: captured, key: "input" }, undefined, toolChoice), { payload: rebuilt, sharedPrefix: false });
	const withEffort = { ...captured, input: [...captured.input, { type: "configuration_update", reasoning: { effort: "high" } }] };
	assert.deepEqual(summaryPayload(rebuilt, { payload: withEffort, key: "input" }, undefined, toolChoice), { payload: rebuilt, sharedPrefix: false });
});

test("a branch that no longer contains the captured transcript is rejected", () => {
	assert.deepEqual(trailingMessages([entry("a", user("other branch", 5))], [user("fix the bug", 1)]), { reason: "its last message is no longer on this branch" });
	const withSummary = [
		entry("a", user("fix the bug", 1)),
		{ type: "branch_summary", id: "s", parentId: "a", timestamp: "", summary: "...", fromId: "x" } as SessionEntry,
	];
	assert.deepEqual(trailingMessages(withSummary, [user("fix the bug", 1)]), { reason: "a branch_summary entry came after it" });
});

test("a compaction entry the captured request already summarizes does not end the trailing messages", () => {
	const toolResult = user("tool output", 2);
	const call = { role: "assistant", content: [{ type: "text", text: "edit" }], timestamp: 4 } as AgentMessage;
	const compaction = (at: number) => ({ type: "compaction", id: `c${at}`, parentId: null, timestamp: new Date(at).toISOString(), summary: "s", firstKeptEntryId: "a", tokensBefore: 1 }) as SessionEntry;
	const entries = [entry("a", user("fix the bug", 1)), entry("b", toolResult), compaction(3), entry("d", call)];
	const summary = { role: "compactionSummary", summary: "s", tokensBefore: 1, timestamp: 3 } as AgentMessage;
	assert.deepEqual(trailingMessages(entries, [summary, user("fix the bug", 1), toolResult]), { messages: [call] });
	assert.deepEqual(trailingMessages(entries, [user("fix the bug", 1), toolResult]), { reason: "a compaction entry came after it" });
});

test("GPT long retention caches the system prompt for 12 hours under the project's key", () => {
	const turn = { role: "user", content: [{ type: "input_text", text: "fix the bug" }] };
	const options = { ttl: "30m" };
	const request = { model: "gpt-6-luna", prompt_cache_key: "session-1", prompt_cache_options: options, input: [{ role: "developer", content: "You are Pi." }, turn] };
	assert.deepEqual(withSharedPrefixCache(request, "pi-project"), {
		model: "gpt-6-luna",
		prompt_cache_key: "pi-project",
		prompt_cache_options: options,
		input: [{ role: "developer", content: [{ type: "input_text", text: "You are Pi.", prompt_cache_breakpoint: { mode: "explicit", ttl: "12h" } }] }, turn],
	});
	const uncached = { model: "gpt-6-luna", input: request.input };
	assert.equal(withSharedPrefixCache(uncached, "pi-project"), uncached);
	const noOptions = { model: "gpt-6-luna", prompt_cache_key: "session-1", input: request.input };
	assert.equal(withSharedPrefixCache(noOptions, "pi-project"), noOptions);
});

test("a Kimi request gets the 1-hour cache option only when Pi asked for its longer cache", () => {
	const messages = [{ role: "user", content: "hi" }];
	assert.deepEqual(withKimiLongCache({ model: "kimi-k3", messages, prompt_cache_retention: "24h" }), {
		model: "kimi-k3",
		messages,
		prompt_cache_retention: "24h",
		prompt_cache_options: { mode: "implicit", ttl: "1h" },
	});
	const short = { model: "kimi-k3", messages };
	assert.equal(withKimiLongCache(short), short);
});

test("the summary ends with one set of file lists, merged with the previous compaction's, even when the model copied the old ones", () => {
	const text = "## Goal\nEdit notes.\n\n<modified-files>\nold.txt\n</modified-files>";
	const fileOps = { read: new Set(["a.ts", "notes.txt"]), written: new Set<string>(), edited: new Set(["notes.txt"]) };
	const checkpoint = checkpointSummary(text, fileOps, [], { readFiles: ["b.ts"], modifiedFiles: ["old.txt"] });

	assert.equal(checkpoint.summary, "## Goal\nEdit notes.\n\n<read-files>\na.ts\nb.ts\n</read-files>\n\n<modified-files>\nnotes.txt\nold.txt\n</modified-files>");
	assert.deepEqual(new Set(checkpoint.readFiles), new Set(["a.ts", "b.ts"]));
	assert.deepEqual(new Set(checkpoint.modifiedFiles), new Set(["notes.txt", "old.txt"]));
});

const toolCalls = (made: [string, string][]) => made.map(([name, path], index) => ({ type: "toolCall", id: `t${index}`, name, arguments: { path } }));
const fileCalls = (made: [string, string][]) => ({ role: "assistant", content: toolCalls(made), timestamp: 1 }) as unknown as AgentMessage;

test("a long session's summary lists only the files used last, and the full list is still carried to the next compaction", () => {
	const paths = (prefix: string, count: number) => Array.from({ length: count }, (_, index) => `${prefix}${String(index).padStart(3, "0")}.ts`);
	const listed = (summary: string) => /<read-files>\n([\s\S]*?)\n<\/read-files>/.exec(summary)?.[1].split("\n") ?? [];
	const read = (files: string[], previous: unknown) => {
		const messages = [fileCalls(files.map((path) => ["read", path]))];
		return checkpointSummary("## Goal\nPort it.", { read: new Set(files), written: new Set(), edited: new Set() }, messages, previous);
	};

	const first = read(paths("z-old", 90), undefined);
	assert.equal(listed(first.summary).length, 90);

	const second = read([...paths("a-new", 60), "z-old000.ts"], first);
	assert.deepEqual(listed(second.summary), [...paths("a-new", 60), "z-old000.ts", ...paths("z-old", 90).slice(-39), "(50 files used earlier are not listed)"]);
	assert.equal(second.readFiles.length, 150);

	const third = read([], second);
	assert.deepEqual(listed(third.summary), listed(second.summary));
});

test("the files used last are the ones the latest file tool calls name, whether the model or a codemode script made the call", () => {
	const many = Array.from({ length: 100 }, (_, index): [string, string] => ["edit", `many${index}.ts`]);
	const messages = [
		fileCalls([["edit", "first.ts"], ...many, ["write", "latest.ts"], ["http_request", "many0.ts"]]),
		{ role: "toolResult", toolCallId: "s", toolName: "codemode", content: [], isError: false, nestedCalls: { calls: toolCalls([["edit", "first.ts"]]) }, timestamp: 2 } as unknown as AgentMessage,
	];
	const fileOps = { read: new Set<string>(), written: new Set(["latest.ts"]), edited: new Set(["first.ts", ...many.map(([, path]) => path)]) };

	const { summary, modifiedFiles } = checkpointSummary("## Goal", fileOps, messages, undefined);
	assert.deepEqual(modifiedFiles, [...many.map(([, path]) => path), "latest.ts", "first.ts"]);
	assert.match(summary, /\nlatest\.ts\n/);
	assert.match(summary, /\nfirst\.ts\n/);
	assert.match(summary, /\(2 files used earlier are not listed\)/);
});

test("reading a file modified before the previous compaction counts as using it, and it stays listed as modified", () => {
	const modifiedFiles = ["old.ts", ...Array.from({ length: 100 }, (_, index) => `many${index}.ts`)];
	const fileOps = { read: new Set(["old.ts"]), written: new Set<string>(), edited: new Set<string>() };
	const checkpoint = checkpointSummary("## Goal", fileOps, [fileCalls([["read", "old.ts"]])], { readFiles: [], modifiedFiles });
	assert.equal(checkpoint.modifiedFiles.at(-1), "old.ts");
	assert.deepEqual(checkpoint.readFiles, []);
	assert.match(checkpoint.summary, /<modified-files>\n[\s\S]*\nold\.ts\n/);
});

const reply = (stopReason: "stop" | "length", output: number) => {
	const message = fauxAssistantMessage("## Goal", { stopReason });
	return { ...message, usage: { ...message.usage, output, cacheRead: 1_000, cost: { ...message.usage.cost, total: 0.25 } } };
};

test("a summary cut off at the output limit is asked for once more at half the length, and both requests are paid for", async () => {
	const asked: number[] = [];
	const replies = [reply("length", 13_107), reply("stop", 3_000)];
	const result = await boundedSummary(13_107, async (maxWords) => {
		asked.push(maxWords);
		return replies[asked.length - 1];
	});
	assert.deepEqual(asked, [3_000, 1_500]);
	assert.equal(result.response, replies[1]);
	assert.equal(result.retried, true);
	assert.equal(result.usage.output, 16_107);
	assert.equal(result.usage.cacheRead, 2_000);
	assert.equal(result.usage.cost.total, 0.5);
});

test("no second summary is asked for when the first one finished, or when the context left no room for a shorter one", async () => {
	for (const only of [reply("stop", 4_000), reply("length", 16)]) {
		let requests = 0;
		const result = await boundedSummary(13_107, async () => {
			requests++;
			return only;
		});
		assert.equal(requests, 1);
		assert.deepEqual(result, { response: only, usage: only.usage, retried: false });
	}
});

test("a model with a small output limit is asked for a summary that fits it", async () => {
	let asked = 0;
	await boundedSummary(4_000, async (maxWords) => {
		asked = maxWords;
		return reply("stop", 900);
	});
	assert.equal(asked, 1_000);
});
