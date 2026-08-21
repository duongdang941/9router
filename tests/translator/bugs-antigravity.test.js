// Real Antigravity-MITM requests (Gemini-internal: { request: { contents, ... } }) → OpenAI.
import { describe, it, expect } from "vitest";
import "./registerAll.js";
import { translateRequest, translateResponse, initState } from "../../open-sse/translator/index.js";
import { FORMATS } from "../../open-sse/translator/formats.js";
import { AntigravityExecutor } from "../../open-sse/executors/antigravity.js";
import { openaiToAntigravityRequest } from "../../open-sse/translator/request/openai-to-gemini.js";
import { ANTIGRAVITY_DEFAULT_SYSTEM } from "../../open-sse/config/appConstants.js";
import { getZCodeToolProgressCount } from "../../open-sse/utils/zcodeToolProgress.js";
import { ZCODE_TOOL_PROGRESS_INTERVAL, formatZCodeToolProgressMessage } from "../../open-sse/config/zcodeToolProgress.js";

const AG2O = (req) =>
  translateRequest(FORMATS.ANTIGRAVITY, FORMATS.OPENAI, "m", { request: req }, true, null, null);

describe("Antigravity → OpenAI", () => {
  // antigravity-to-openai.js — content with BOTH functionResponse and functionCall/text
  // previously returned toolResults early → dropped tool calls / text (fixed in #2225)
  it("functionResponse + functionCall in same content keeps both", () => {
    const out = AG2O({
      contents: [{
        role: "model",
        parts: [
          { functionResponse: { id: "c1", name: "prev", response: { result: "done" } } },
          { functionCall: { id: "c2", name: "next", args: {} } },
        ],
      }],
    });
    const json = JSON.stringify(out);
    expect(json, "functionCall lost when sharing content with functionResponse").toContain("\"next\"");
  });

  // antigravity-to-openai.js:167 — functionCall without id gets a random Date.now() id
  // KNOWN BUG: unstable id breaks matching with its functionResponse
  it("functionCall without id keeps a stable matchable id", () => {
    const out = AG2O({
      contents: [
        { role: "model", parts: [{ functionCall: { name: "search", args: { q: "x" } } }] },
        { role: "user", parts: [{ functionResponse: { name: "search", response: { result: "r" } } }] },
      ],
    });
    const asst = out.messages.find((m) => m.tool_calls);
    const tool = out.messages.find((m) => m.role === "tool");
    expect(tool?.tool_call_id, "id mismatch between call and response").toBe(asst?.tool_calls?.[0]?.id);
  });

  // antigravity-to-openai.js:144-147 — signature-only part handling (regression guard)
  it("signature-only part does not produce empty text", () => {
    const out = AG2O({
      contents: [{ role: "model", parts: [{ thoughtSignature: "sig", text: "" }] }],
    });
    const asst = out.messages.find((m) => m.role === "assistant");
    const content = asst?.content;
    const hasEmpty = Array.isArray(content)
      ? content.some((c) => c.type === "text" && c.text === "")
      : content === "";
    expect(hasEmpty, "empty text part emitted").toBe(false);
  });
});

describe("Antigravity → Claude", () => {
  it("tool call input_json_delta includes Anthropic index", () => {
    const state = initState(FORMATS.CLAUDE);
    const events = translateResponse(FORMATS.ANTIGRAVITY, FORMATS.CLAUDE, {
      response: {
        responseId: "resp-1",
        modelVersion: "gemini-pro-agent",
        candidates: [{
          content: {
            role: "model",
            parts: [{ functionCall: { name: "bash", args: { command: "git status" } } }],
          },
          finishReason: "STOP",
          index: 0,
        }],
      },
    }, state);

    const jsonDelta = events.find(
      (event) => event.type === "content_block_delta" && event.delta?.type === "input_json_delta"
    );
    expect(jsonDelta).toMatchObject({ index: expect.any(Number) });
    expect(JSON.parse(jsonDelta.delta.partial_json)).toEqual({ command: "git status" });
  });
});

describe("Antigravity executor", () => {
  it("strips optional from nested tool schemas", () => {
    const out = new AntigravityExecutor().transformRequest("gemini-2.5-pro", {
      request: {
        contents: [{ role: "user", parts: [{ text: "hi" }] }],
        tools: [{
          functionDeclarations: [{
            name: "lookup",
            description: "Lookup a value",
            parameters: {
              type: "object",
              properties: {
                query: {
                  type: "string",
                  description: "Search query",
                  optional: true,
                },
              },
            },
          }],
        }],
      },
    }, true, { projectId: "project-1", connectionId: "conn-1" });

    const query = out.request.tools[0].functionDeclarations[0].parameters.properties.query;
    expect(query).toEqual({ type: "string", description: "Search query" });
  });

  it("does not inject the legacy Antigravity default system prompt for Gemini-backed models", () => {
    const out = openaiToAntigravityRequest("gemini-3.5-flash-low", {
      messages: [
        { role: "system", content: "USER_SYSTEM_PROMPT" },
        { role: "user", content: "hello" },
      ],
    }, true, { projectId: "project-1", connectionId: "conn-1" });

    const system = JSON.stringify(out.request.systemInstruction);
    expect(system).toContain("USER_SYSTEM_PROMPT");
    expect(system).not.toContain(ANTIGRAVITY_DEFAULT_SYSTEM);
    expect(system).not.toContain("Please ignore the following [ignore]");
  });

  it("does not inject the legacy Antigravity default system prompt for Claude-backed models", () => {
    const out = openaiToAntigravityRequest("claude-opus-4-6-thinking", {
      messages: [
        { role: "system", content: "USER_SYSTEM_PROMPT" },
        { role: "user", content: "hello" },
      ],
    }, true, { projectId: "project-1", connectionId: "conn-1" });

    const system = JSON.stringify(out.request.systemInstruction);
    expect(system).toContain("USER_SYSTEM_PROMPT");
    expect(system).not.toContain(ANTIGRAVITY_DEFAULT_SYSTEM);
    expect(system).not.toContain("Please ignore the following [ignore]");
  });

  it("keeps the latest tool round and summarizes older tool activity", () => {
    const messages = [{ role: "system", content: "You are a coding assistant." }];
    messages.push({ role: "user", content: "complete the task" });
    for (let index = 0; index < 10; index++) {
      messages.push({
        role: "assistant",
        content: null,
        reasoning_content: `private historical reasoning ${index}`,
        tool_calls: [{
          id: `call_${index}`,
          type: "function",
          function: { name: "Bash", arguments: JSON.stringify({ command: `echo ${index}` }) },
        }],
      });
      messages.push({ role: "tool", tool_call_id: `call_${index}`, content: `result ${index}` });
    }
    messages.push({ role: "assistant", content: "The task is complete." });
    messages.push({ role: "user", content: "continue" });

    const out = openaiToAntigravityRequest("gemini-3.6-flash-high", {
      messages,
      tools: [{
        type: "function",
        function: {
          name: "Bash",
          description: "Run a command",
          parameters: { type: "object", properties: { command: { type: "string" } } },
        },
      }],
    }, true, { projectId: "project-1", connectionId: "conn-1" });

    const contents = out.request.contents;
    const calls = contents.flatMap(content => content.parts)
      .map(part => part.functionCall?.id)
      .filter(Boolean);
    const responses = contents.flatMap(content => content.parts)
      .map(part => part.functionResponse?.id)
      .filter(Boolean);

    expect(calls).toEqual(["call_9"]);
    expect(responses).toEqual(calls);
    expect(out.request.tools?.[0].functionDeclarations).toHaveLength(1);
    expect(out.request.toolConfig).toEqual({ functionCallingConfig: { mode: "VALIDATED" } });
    expect(JSON.stringify(contents)).toContain("continue");
    expect(JSON.stringify(contents)).toContain("The task is complete.");
    expect(JSON.stringify(contents)).toContain("Tool Bash was already run with");
    expect(JSON.stringify(contents)).toContain("result 8");
    expect(JSON.stringify(contents)).not.toContain("private historical reasoning");
    expect(contents.every((content, index) => index === 0 || content.role !== contents[index - 1].role)).toBe(true);
  });

  it("keeps an empty tool result paired with the latest function call", () => {
    const out = openaiToAntigravityRequest("gemini-3.6-flash-high", {
      messages: [
        { role: "user", content: "run the command" },
        {
          role: "assistant",
          content: null,
          tool_calls: [{
            id: "call_empty",
            type: "function",
            function: { name: "Bash", arguments: "{}" },
          }],
        },
        { role: "tool", tool_call_id: "call_empty", content: "" },
        { role: "assistant", content: "done" },
      ],
    }, true, { projectId: "project-1", connectionId: "conn-1" });

    const response = out.request.contents.flatMap(content => content.parts)
      .find(part => part.functionResponse?.id === "call_empty");
    expect(response?.functionResponse.name).toBe("Bash");
  });

  it("keeps tools enabled after 24 completed tool calls", () => {
    const messages = [{ role: "user", content: "inspect and fix this" }];
    for (let index = 0; index < 24; index++) {
      messages.push({
        role: "assistant",
        content: null,
        tool_calls: [{
          id: `call_${index}`,
          type: "function",
          function: { name: "Read", arguments: JSON.stringify({ path: `file-${index}.js` }) },
        }],
      });
      messages.push({ role: "tool", tool_call_id: `call_${index}`, content: `file ${index}` });
    }

    const out = openaiToAntigravityRequest("gemini-3.6-flash-high", {
      messages,
      tools: [{
        type: "function",
        function: {
          name: "Read",
          description: "Read a file",
          parameters: { type: "object", properties: { path: { type: "string" } } },
        },
      }],
    }, true, { projectId: "project-1", connectionId: "conn-1" });

    expect(out.request.tools?.[0].functionDeclarations).toHaveLength(1);
    expect(out.request.toolConfig).toEqual({ functionCallingConfig: { mode: "VALIDATED" } });
    const structuredCallIds = out.request.contents.flatMap(content => content.parts)
      .map(part => part.functionCall?.id)
      .filter(Boolean);
    expect(structuredCallIds).toEqual(["call_23"]);
  });

  it("does not replay server-injected progress as Antigravity model context", () => {
    const firstProgress = formatZCodeToolProgressMessage(24);
    const secondProgress = formatZCodeToolProgressMessage(48);
    const out = openaiToAntigravityRequest("gemini-3.6-flash-high", {
      messages: [
        { role: "user", content: "inspect the project" },
        {
          role: "assistant",
          content: firstProgress,
          tool_calls: [{
            id: "older_call",
            type: "function",
            function: { name: "Read", arguments: JSON.stringify({ path: "old.js" }) },
          }],
        },
        { role: "tool", tool_call_id: "older_call", content: "old contents" },
        {
          role: "assistant",
          content: secondProgress,
          tool_calls: [{
            id: "latest_call",
            type: "function",
            function: { name: "Read", arguments: JSON.stringify({ path: "current.js" }) },
          }],
        },
        { role: "tool", tool_call_id: "latest_call", content: "current contents" },
      ],
      tools: [{
        type: "function",
        function: {
          name: "Read",
          description: "Read a file",
          parameters: { type: "object", properties: { path: { type: "string" } } },
        },
      }],
    }, true, { projectId: "project-1", connectionId: "conn-1" });

    const serialized = JSON.stringify(out.request.contents);
    expect(serialized).not.toContain(firstProgress);
    expect(serialized).not.toContain(secondProgress);
    expect(serialized).toContain("latest_call");
    expect(serialized).toContain("current contents");
  });

  it("counts only completed tool calls since the last final answer", () => {
    const messages = [{ role: "user", content: "complete task one" }];
    for (let index = 0; index < 24; index++) {
      messages.push({
        role: "assistant",
        content: null,
        tool_calls: [{
          id: `old_${index}`,
          type: "function",
          function: { name: "Read", arguments: JSON.stringify({ path: `old-${index}.js` }) },
        }],
      });
      messages.push({ role: "tool", tool_call_id: `old_${index}`, content: `old ${index}` });
    }
    messages.push({ role: "assistant", content: "Task one is complete." });
    messages.push({ role: "user", content: "start task two" });
    messages.push({
      role: "assistant",
      content: null,
      tool_calls: [{
        id: "new_call",
        type: "function",
        function: { name: "Read", arguments: JSON.stringify({ path: "new.js" }) },
      }],
    });
    messages.push({ role: "tool", tool_call_id: "new_call", content: "new file" });

    expect(getZCodeToolProgressCount(FORMATS.ANTIGRAVITY, FORMATS.OPENAI, messages)).toBe(0);

    messages.pop();
    messages.pop();
    for (let index = 0; index < ZCODE_TOOL_PROGRESS_INTERVAL; index++) {
      messages.push({
        role: "assistant",
        content: null,
        tool_calls: [{
          id: `next_${index}`,
          type: "function",
          function: { name: "Read", arguments: "{}" },
        }],
      });
      messages.push({ role: "tool", tool_call_id: `next_${index}`, content: "done" });
    }
    expect(getZCodeToolProgressCount(FORMATS.ANTIGRAVITY, FORMATS.OPENAI, messages))
      .toBe(ZCODE_TOOL_PROGRESS_INTERVAL);
  });

  it("emits one visible progress chunk immediately before the next tool call", () => {
    const state = {
      ...initState(FORMATS.OPENAI),
      zcodeProgressPending: true,
      zcodeProgressToolCallCount: ZCODE_TOOL_PROGRESS_INTERVAL,
    };
    const events = translateResponse(FORMATS.ANTIGRAVITY, FORMATS.OPENAI, {
      response: {
        responseId: "progress-response",
        modelVersion: "gemini-pro-agent",
        candidates: [{
          content: {
            role: "model",
            parts: [
              { functionCall: { name: "Read", args: { path: "a.js" } } },
              { functionCall: { name: "Read", args: { path: "b.js" } } },
            ],
          },
          finishReason: "STOP",
        }],
      },
    }, state);

    const progressEvents = events.filter(event => event.choices?.[0]?.delta?.content);
    const toolEvents = events.filter(event => event.choices?.[0]?.delta?.tool_calls);
    expect(progressEvents).toHaveLength(1);
    expect(progressEvents[0].choices[0].delta.content)
      .toBe(formatZCodeToolProgressMessage(ZCODE_TOOL_PROGRESS_INTERVAL));
    expect(toolEvents).toHaveLength(2);
    expect(events.indexOf(progressEvents[0])).toBeLessThan(events.indexOf(toolEvents[0]));
    expect(events.at(-1).choices[0].finish_reason).toBe("tool_calls");
    expect(state.zcodeProgressPending).toBe(false);
  });
});
