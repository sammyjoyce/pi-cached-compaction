import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { contentText, type AssistantMessage, type Message, type Usage } from "@earendil-works/pi-ai";
import {
	buildSessionProjection,
	convertToLlm,
	estimateTokens,
	serializeConversation,
	sessionEntryToContextMessages,
	type FileOperations,
	type SessionBeforeCompactEvent,
	type SessionEntry,
} from "@earendil-works/pi-coding-agent";

const CONTEXT_FREE_ENTRY_TYPES = new Set(["custom", "label", "session_info", "usage", "thinking_level_change"]);
const MESSAGE_ARRAY_KEYS = ["messages", "input"] as const;
const OUTPUT_LIMIT_KEYS = new Set(["max_tokens", "max_output_tokens", "max_completion_tokens"]);
const PI_PROMPT_CHARS = 1_200;
const TARGET_SUMMARY_WORDS = 3_000;
// Summaries are full of paths and identifiers: GPT spends about 2 output tokens per word on them, Claude 3 to 5.
const TOKENS_PER_WORD = 4;
const MAX_LISTED_FILES = 100;
const FILE_TOOLS = new Set(["read", "write", "edit"]);

export type Payload = Record<string, unknown>;

export interface CachedPrefix {
	payload: Payload;
	key: string;
}

export function isPlainObject(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function messageArrayKey(payload: Payload): string | undefined {
	return MESSAGE_ARRAY_KEYS.find((key) => Array.isArray(payload[key]));
}

function sameMessage(a: AgentMessage, b: AgentMessage): boolean {
	// Pi stamps a custom message's entry when it saves it, which can be after it was sent.
	if (a.role === "custom" && b.role === "custom") return a.customType === b.customType && JSON.stringify(a.content) === JSON.stringify(b.content);
	if (a.role !== b.role || a.timestamp !== b.timestamp) return false;
	return a.role !== "toolResult" || b.role !== "toolResult" || a.toolCallId === b.toolCallId;
}

function entryMessage(entry: SessionEntry): AgentMessage | undefined {
	if (entry.type === "message") return entry.message;
	if (entry.type === "custom_message") return sessionEntryToContextMessages(entry)[0];
	return undefined;
}

export function trailingMessages(entries: SessionEntry[], transcript: AgentMessage[]): { messages: AgentMessage[] } | { reason: string } {
	const lastIndex = transcript.findLastIndex((message) => message.role !== "system");
	const last = transcript[lastIndex];
	const index = !last
		? -1
		: last.role === "custom"
			? entries.findIndex((entry) => entry.type === "custom_message" && Date.parse(entry.timestamp) >= last.timestamp && sameMessage(sessionEntryToContextMessages(entry)[0], last))
			: entries.findLastIndex((entry) => entry.type === "message" && sameMessage(entry.message, last));
	if (index === -1) return { reason: "its last message is no longer on this branch" };
	const capturedUpdates = transcript.slice(lastIndex + 1);
	const messages: AgentMessage[] = [];
	for (const entry of entries.slice(index + 1)) {
		const message = entryMessage(entry);
		if (message?.role === "system" && capturedUpdates.some((sent) => sameMessage(sent, message))) continue;
		if (message) messages.push(message);
		else if (entry.type === "compaction" && transcript.some((message) => message.role === "compactionSummary" && message.timestamp === Date.parse(entry.timestamp))) continue;
		else if (!CONTEXT_FREE_ENTRY_TYPES.has(entry.type)) return { reason: `a ${entry.type} entry came after it` };
	}
	return { messages };
}

// Pi drops the declarations a `prepareLoadout` hook hides from each request, after `context_with_system` has run.
export function withoutHiddenDeclarations(messages: AgentMessage[], hidden: ReadonlySet<string>): AgentMessage[] {
	if (hidden.size === 0) return messages;
	return messages.map((message) => {
		if (message.role !== "system" || (!message.toolsAdded && !message.toolsRemoved)) return message;
		const { toolsAdded, toolsRemoved, ...rest } = message;
		const added = toolsAdded?.filter((tool) => !hidden.has(tool.name)) ?? [];
		const removed = toolsRemoved?.filter((tool) => !hidden.has(tool.name)) ?? [];
		return { ...rest, ...(added.length > 0 ? { toolsAdded: added } : {}), ...(removed.length > 0 ? { toolsRemoved: removed } : {}) };
	});
}

function canonical(value: unknown): string {
	// Pi moves the cache breakpoint to the newest message on every request.
	return JSON.stringify(value, (key, field) => (key === "cache_control" ? undefined : field)) ?? "undefined";
}

export interface PrefixMismatch {
	reason: string;
	captured?: string;
	rebuilt?: string;
}

function difference(reason: string, captured: string, rebuilt: string): PrefixMismatch {
	let at = 0;
	while (at < captured.length && captured[at] === rebuilt[at]) at++;
	const from = Math.max(0, at - 40);
	return { reason, captured: captured.slice(from, at + 160), rebuilt: rebuilt.slice(from, at + 160) };
}

function verifiedMessages(captured: Payload, rebuilt: Payload, key: string, cacheNeutral: ReadonlySet<string>): unknown[] | PrefixMismatch {
	for (const field of new Set([...Object.keys(captured), ...Object.keys(rebuilt)])) {
		if (field === key || OUTPUT_LIMIT_KEYS.has(field) || cacheNeutral.has(field)) continue;
		const [was, now] = [canonical(captured[field]), canonical(rebuilt[field])];
		if (was !== now) return difference(`request field "${field}" differs`, was, now);
	}
	const before = captured[key] as unknown[];
	const after = rebuilt[key];
	if (!Array.isArray(after)) return { reason: `request has no "${key}" array` };
	let end = before.length;
	// The active effort trails the cache breakpoint, and the next request moves it after the new turns.
	while (end > 0 && isTrailingEffort(before[end - 1])) end--;
	if (after.length <= end) return { reason: "request is shorter than the cached one" };
	for (let index = 0; index < end; index++) {
		const [was, now] = [canonical(before[index]), canonical(after[index])];
		if (was !== now) return difference(`message ${index} differs`, was, now);
	}

	// Pi can replace the hidden set after a tool call without notifying extensions.
	const messages = after.slice(0, end);
	for (const item of after.slice(end)) {
		if (isPlainObject(item) && Array.isArray(item.tools) && item.tools.length > 0) {
			return { reason: "the summary adds tool declarations after the cached request" };
		}
		if (isPlainObject(item) && item.role === "system" && Array.isArray(item.content) && item.content.length > 0) {
			const content = item.content.filter((block) => !isPlainObject(block) || (block.type !== "tool_addition" && block.type !== "tool_removal"));
			if (content.length > 0) messages.push({ ...item, content });
		} else messages.push(item);
	}
	return messages;
}

function isTrailingEffort(item: unknown): boolean {
	if (!isPlainObject(item)) return false;
	if (item.type === "configuration_update") return true;
	return item.role === "system" && isPlainObject(item.output_config) && "effort" in item.output_config;
}

export function withSharedPrefixCache(payload: Payload, cacheKey: string): Payload {
	const input = payload.input;
	if (typeof payload.prompt_cache_key !== "string" || !isPlainObject(payload.prompt_cache_options) || !Array.isArray(input)) return payload;
	const [first, ...rest] = input;
	if (!isPlainObject(first) || first.role !== "developer" || typeof first.content !== "string") return payload;
	const content = [{ type: "input_text", text: first.content, prompt_cache_breakpoint: { mode: "explicit", ttl: "12h" } }];
	return { ...payload, prompt_cache_key: cacheKey, input: [{ ...first, content }, ...rest] };
}

export function withKimiLongCache(payload: Payload): Payload {
	if (payload.prompt_cache_retention !== "24h" || "prompt_cache_options" in payload) return payload;
	return { ...payload, prompt_cache_options: { mode: "implicit", ttl: "1h" } };
}

export function summaryPayload(
	params: unknown,
	prefix: CachedPrefix,
	sharedKey: string | undefined,
	cacheNeutral: ReadonlySet<string>,
): { sharedPrefix: boolean } & ({ payload: Payload } | PrefixMismatch) {
	if (!isPlainObject(params)) return { reason: "the provider payload is not an object", sharedPrefix: false };
	const shared = sharedKey ? withSharedPrefixCache(params, sharedKey) : params;
	const sharedPrefix = shared !== params;
	const missing = Object.keys(prefix.payload).filter((field) => !(field in shared));
	const payload = { ...shared, ...Object.fromEntries(missing.map((field) => [field, prefix.payload[field]])) };
	const messages = verifiedMessages(prefix.payload, payload, prefix.key, cacheNeutral);
	if (!Array.isArray(messages)) return { ...messages, sharedPrefix };
	return { payload: { ...payload, [prefix.key]: messages }, sharedPrefix };
}

function messagePreview(message: Message): string | undefined {
	let text: string | undefined;
	if (message.role === "user") {
		text = contentText(message.content);
	} else if (message.role === "assistant") {
		text = message.content
			.flatMap((block) => (block.type === "text" ? [block.text] : block.type === "toolCall" ? [`[tool call: ${block.name} ${JSON.stringify(block.arguments)}]`] : []))
			.join("\n");
	}
	text = text?.trim();
	if (!text) return undefined;
	return text.length > 400 ? `${text.slice(0, 400)}…` : text;
}

export interface KeptStart {
	text: string;
	fromEnd: number;
	count: number;
}

export function keptStart(entries: SessionEntry[], firstKeptEntryId: string, conversation: AgentMessage[]): KeptStart | undefined {
	const projected = buildSessionProjection(entries).entries;
	const start = projected.findIndex((entry) => entry.sourceEntry.id === firstKeptEntryId);
	if (start === -1) return undefined;
	const sent = conversation.filter((message) => convertToLlm([message]).length > 0);
	let at = -1;
	for (const message of projected.slice(start).flatMap((entry) => entry.messages)) {
		at = sent.findLastIndex((candidate) => sameMessage(candidate, message));
		if (at !== -1) break;
	}
	if (at === -1) return undefined;
	const previews = convertToLlm(sent.slice(at)).map(messagePreview);
	const text = previews[0];
	return text ? { text, fromEnd: previews.filter((preview) => preview === text).length, count: previews.length } : undefined;
}

export function summaryInstruction(kept: KeptStart, customInstructions: string | undefined, maxWords: number): string {
	const repeated = kept.fromEnd > 1 ? ` Several kept messages begin with this text: it is number ${kept.fromEnd} of them, counting back from the end.` : "";
	const toolCalls = kept.text.includes("[tool call: ") ? " Tool calls are written as [tool call: name arguments]." : "";
	const focus = customInstructions?.trim() ? `\n\nAdditional focus: ${customInstructions.trim()}` : "";
	return `Stop working on the task and do not call any tools. Write a structured context checkpoint summary of the earlier part of the conversation above. Another LLM will continue the work from your summary, followed by the last ${kept.count} messages of the conversation, which stay in context verbatim.

The kept messages start with the message that begins with the text below.${repeated}${toolCalls}

<kept-start>
${kept.text}
</kept-start>

Summarize only the messages before it, as if the conversation ended right there. Done lists only work finished before it. Whatever happens from that message on, including its tool calls, their results, and later replies, has not happened as far as your summary knows: leave it out, or list it under Next Steps if it was already planned.

If the conversation starts with an earlier summary, fold it into the new one: keep its facts, move finished items to Done, and update Next Steps.

Keep the whole summary under ${maxWords} words, even if the earlier summary was longer. To make room, merge finished work into one line per outcome and drop details no later step needs. Always keep the user's constraints, open problems, and next steps.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or "(none)" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages. Reply with the summary only, and stop it right before the message that begins with the <kept-start> text.${focus}`;
}

function addUsage(a: Usage, b: Usage): Usage {
	return {
		...b,
		input: a.input + b.input,
		output: a.output + b.output,
		cacheRead: a.cacheRead + b.cacheRead,
		cacheWrite: a.cacheWrite + b.cacheWrite,
		cacheWrite1h: a.cacheWrite1h === undefined && b.cacheWrite1h === undefined ? undefined : (a.cacheWrite1h ?? 0) + (b.cacheWrite1h ?? 0),
		reasoning: a.reasoning === undefined && b.reasoning === undefined ? undefined : (a.reasoning ?? 0) + (b.reasoning ?? 0),
		totalTokens: a.totalTokens + b.totalTokens,
		cost: {
			...b.cost,
			input: a.cost.input + b.cost.input,
			output: a.cost.output + b.cost.output,
			cacheRead: a.cost.cacheRead + b.cost.cacheRead,
			cacheWrite: a.cost.cacheWrite + b.cost.cacheWrite,
			total: a.cost.total + b.cost.total,
		},
	};
}

// Pi's own compaction has no length target, so falling back because a summary was too long makes the next one longer still.
export async function boundedSummary(
	maxTokens: number,
	send: (maxWords: number) => Promise<AssistantMessage>,
): Promise<{ response: AssistantMessage; usage: Usage; retried: boolean }> {
	const maxWords = Math.min(TARGET_SUMMARY_WORDS, Math.floor(maxTokens / TOKENS_PER_WORD));
	const first = await send(maxWords);
	const shorter = Math.floor(maxWords / 2);
	// A reply cut off before this point ran out of context, not output, and a shorter one would be cut off too.
	if (first.stopReason !== "length" || first.usage.output < shorter * TOKENS_PER_WORD) return { response: first, usage: first.usage, retried: false };
	const second = await send(shorter);
	return { response: second, usage: addUsage(first.usage, second.usage), retried: true };
}

// Pi's chars/4 estimate is scaled by how the provider counted the summary request's messages.
export function piCompactionInput(
	{ messagesToSummarize, turnPrefixMessages, isSplitTurn, previousSummary }: SessionBeforeCompactEvent["preparation"],
	sent: AgentMessage[],
	sentTokens: number,
): number {
	const requestChars = (messages: AgentMessage[]) => serializeConversation(convertToLlm(messages)).length + PI_PROMPT_CHARS;
	const splitTurn = isSplitTurn && turnPrefixMessages.length > 0;
	let chars = splitTurn ? requestChars(turnPrefixMessages) : 0;
	if (!splitTurn || messagesToSummarize.length > 0) chars += requestChars(messagesToSummarize) + (previousSummary?.length ?? 0);
	const estimated = sent.reduce((sum, message) => sum + estimateTokens(message), 0);
	return Math.ceil((chars / 4) * (sentTokens / estimated));
}

// Pi keeps reads, writes, and edits in separate sets, so only the tool calls show which file was used last.
function filesByUse(messages: AgentMessage[]): string[] {
	const files: string[] = [];
	const add = (tool: string, path: unknown) => {
		if (FILE_TOOLS.has(tool) && typeof path === "string") files.push(path);
	};
	for (const message of messages) {
		if (message.role === "assistant") {
			for (const block of message.content) if (block.type === "toolCall") add(block.name, block.arguments.path);
		} else if (message.role === "toolResult") {
			for (const call of message.nestedCalls?.calls ?? []) add(call.name, call.arguments?.path);
		}
	}
	return files;
}

function leastRecentFirst(previous: unknown, current: Iterable<string>, used: string[]): string[] {
	const files = new Set([...(Array.isArray(previous) ? previous.filter((file) => typeof file === "string") : []), ...current]);
	for (const file of used) if (files.delete(file)) files.add(file);
	return [...files];
}

function fileSection(tag: string, files: string[]): string {
	if (files.length === 0) return "";
	const lines = files.slice(-MAX_LISTED_FILES).sort();
	if (files.length > MAX_LISTED_FILES) lines.push(`(${files.length - MAX_LISTED_FILES} files used earlier are not listed)`);
	return `<${tag}>\n${lines.join("\n")}\n</${tag}>`;
}

// Pi carries file lists forward only from its own compactions, so this merges the previous `details`.
// The summary lists the files used last; `details` keeps every file, least recently used first.
export function checkpointSummary(
	text: string,
	fileOps: FileOperations,
	summarized: AgentMessage[],
	previousDetails: unknown,
): { summary: string; readFiles: string[]; modifiedFiles: string[] } {
	const used = filesByUse(summarized);
	const previous = isPlainObject(previousDetails) ? previousDetails : {};
	const modifiedFiles = leastRecentFirst(previous.modifiedFiles, [...fileOps.written, ...fileOps.edited], used);
	const modified = new Set(modifiedFiles);
	const readFiles = leastRecentFirst(previous.readFiles, fileOps.read, used).filter((file) => !modified.has(file));
	const sections = [
		text.replace(/<(read-files|modified-files)>[\s\S]*?<\/\1>/g, "").trim(),
		fileSection("read-files", readFiles),
		fileSection("modified-files", modifiedFiles),
	];
	return { summary: sections.filter(Boolean).join("\n\n"), readFiles, modifiedFiles };
}
