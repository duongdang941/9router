import { register } from "../index.js";
import { FORMATS } from "../formats.js";
import { DEFAULT_THINKING_AG_SIGNATURE, DEFAULT_THINKING_GEMINI_CLI_SIGNATURE } from "../../config/defaultThinkingSignature.js";
import { isZCodeToolProgressMessage } from "../../config/zcodeToolProgress.js";
import { openaiToClaudeRequestForAntigravity } from "./openai-to-claude.js";
function generateUUID() {
  return crypto.randomUUID();
}

import {
  DEFAULT_SAFETY_SETTINGS,
  convertOpenAIContentToParts,
  extractTextContent,
  tryParseJSON,
  generateRequestId,
  generateSessionId,
  generateProjectId,
  cleanJSONSchemaForAntigravity
} from "../formats/gemini.js";
import { deriveSessionId, toNumericSessionId } from "../../utils/sessionManager.js";
import { ROLE, GEMINI_ROLE, OPENAI_BLOCK, CLAUDE_BLOCK } from "../schema/index.js";

// Sanitize function names for Gemini API.
// Gemini requires: starts with [a-zA-Z_], followed by [a-zA-Z0-9_.:\-], max 64 chars.
// Replace any invalid character with '_' and truncate to 64.
function sanitizeGeminiFunctionName(name) {
  if (!name) return "_unknown";
  // Replace any char not in [a-zA-Z0-9_.:\-] with '_'
  let sanitized = name.replace(/[^a-zA-Z0-9_.:\-]/g, "_");
  // First char must be letter or underscore
  if (!/^[a-zA-Z_]/.test(sanitized)) {
    sanitized = "_" + sanitized;
  }
  // Truncate to 64 chars
  return sanitized.substring(0, 64);
}

function normalizeGeminiContents(contents) {
  const out = [];
  for (const c of contents || []) {
    if (!c?.role || !Array.isArray(c.parts) || c.parts.length === 0) continue;
    const last = out.at(-1);
    if (last?.role === c.role) last.parts.push(...c.parts);
    else out.push({ ...c, parts: [...c.parts] });
  }
  return out;
}

// Antigravity validates replayed function call turns strictly, but ZCode needs
// access to the recent tool result in order to keep coding. Keep the latest
// round structured, and convert a bounded set of older calls/results to plain
// transcript text. The model can then see what it already did without trying
// to replay dozens of function-call signatures.
const MAX_STRUCTURED_TOOL_ROUNDS_FOR_ANTIGRAVITY = 1;
const MAX_SUMMARIZED_TOOL_ROUNDS_FOR_ANTIGRAVITY = 12;
const MAX_TOOL_TRANSCRIPT_CHARS_PER_ROUND = 1600;

function asToolTranscriptText(value) {
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value);
  } catch {
    return String(value ?? "");
  }
}

function truncateToolTranscript(value) {
  const text = asToolTranscriptText(value);
  return text.length <= MAX_TOOL_TRANSCRIPT_CHARS_PER_ROUND
    ? text
    : `${text.slice(0, MAX_TOOL_TRANSCRIPT_CHARS_PER_ROUND)}\n[tool output truncated]`;
}

function compactCompletedOpenAIToolHistory(messages, maxStructuredToolRounds = MAX_STRUCTURED_TOOL_ROUNDS_FOR_ANTIGRAVITY) {
  if (!Array.isArray(messages)) {
    return { compactedMessages: messages, summarizedRounds: 0, summarizedCalls: 0 };
  }

  const toolResponses = new Map(
    messages
      .filter(message => message?.role === ROLE.TOOL && message.tool_call_id)
      .map(message => [message.tool_call_id, message.content])
  );
  const completedRounds = messages
    .map((message, index) => ({ message, index }))
    .filter(({ message }) =>
      message?.role === ROLE.ASSISTANT &&
      Array.isArray(message.tool_calls) &&
      message.tool_calls.length > 0 &&
      message.tool_calls.every(toolCall => toolCall?.id && toolResponses.has(toolCall.id))
    );

  if (completedRounds.length <= maxStructuredToolRounds) {
    return { compactedMessages: messages, summarizedRounds: 0, summarizedCalls: 0 };
  }

  const obsoleteRounds = maxStructuredToolRounds === 0
    ? completedRounds
    : completedRounds.slice(0, -maxStructuredToolRounds);
  const summarizedRounds = obsoleteRounds.slice(-MAX_SUMMARIZED_TOOL_ROUNDS_FOR_ANTIGRAVITY);
  const obsoleteAssistantIndexes = new Set(obsoleteRounds.map(({ index }) => index));
  const obsoleteToolCallIds = new Set(
    obsoleteRounds.flatMap(({ message }) => message.tool_calls.map(toolCall => toolCall.id))
  );
  const transcript = summarizedRounds.flatMap(({ message }) => message.tool_calls.map(toolCall => {
    const name = toolCall.function?.name || "tool";
    const args = truncateToolTranscript(toolCall.function?.arguments || "{}");
    const result = truncateToolTranscript(toolResponses.get(toolCall.id));
    return `Tool ${name} was already run with:\n${args}\nResult:\n${result}`;
  }));

  const compactedMessages = messages.flatMap((message, index) => {
    if (message?.role === ROLE.TOOL && obsoleteToolCallIds.has(message.tool_call_id)) return [];
    if (!obsoleteAssistantIndexes.has(index)) return [message];

    // Retain normal assistant text; remove only the tool-call protocol fields.
    const { tool_calls: _toolCalls, ...assistantWithoutToolCalls } = message;
    return assistantWithoutToolCalls.content || assistantWithoutToolCalls.reasoning_content
      ? [assistantWithoutToolCalls]
      : [];
  });

  if (transcript.length > 0) {
    compactedMessages.splice(0, 0, {
      role: ROLE.USER,
      content: `<previous_tool_activity>\nThese commands and results are historical context. Do not repeat them unless necessary.\n\n${transcript.join("\n\n---\n\n")}\n</previous_tool_activity>`,
    });
  }

  const summarizedCalls = summarizedRounds.reduce((count, { message }) => count + message.tool_calls.length, 0);
  if (messages.length >= 80) {
    console.info(
      `[AG_TOOL_HISTORY] source_messages=${messages.length} completed_rounds=${completedRounds.length} ` +
      `summarized_rounds=${summarizedRounds.length} summarized_calls=${summarizedCalls} ` +
      `forwarded_messages=${compactedMessages.length}`
    );
  }
  return { compactedMessages, summarizedRounds: summarizedRounds.length, summarizedCalls };
}

// ZCode returns assistant text and tool_calls together in the next OpenAI
// request. Remove only the exact progress chunk that this server injected;
// regular assistant text associated with a tool call remains intact.
function stripInjectedZCodeProgressFromHistory(messages) {
  let strippedProgressMessages = 0;
  const sanitizedMessages = (messages || []).map(message => {
    if (
      message?.role === ROLE.ASSISTANT &&
      Array.isArray(message.tool_calls) &&
      message.tool_calls.length > 0 &&
      isZCodeToolProgressMessage(message.content)
    ) {
      strippedProgressMessages++;
      return { ...message, content: null };
    }
    return message;
  });

  return { sanitizedMessages, strippedProgressMessages };
}

// `reasoning_content` is display-only data in the OpenAI-compatible protocol.
// It cannot be replayed to Antigravity without the original per-response
// thought signature, which ZCode does not send back. Replaying it with a
// synthetic signature eventually makes Antigravity reject the request.
function stripOpenAIReasoningForAntigravity(messages) {
  let strippedMessages = 0;
  const sanitizedMessages = (messages || []).map(message => {
    if (message?.role !== ROLE.ASSISTANT) return message;

    const { reasoning_content, reasoning, ...messageWithoutReasoning } = message;
    if (reasoning_content !== undefined || reasoning !== undefined) strippedMessages++;
    return messageWithoutReasoning;
  });

  return { sanitizedMessages, strippedMessages };
}

// Diagnostics intentionally expose only structural counts, never prompts,
// tool arguments, tool output, account data, or authentication material.
function logAntigravityPayloadStructure(envelope, sourceMessagesLength, strippedReasoningMessages, strippedProgressMessages, summarizedRounds, summarizedCalls) {
  if (sourceMessagesLength < 80) return;

  const contents = envelope?.request?.contents || [];
  const seenCallNames = new Map();
  const callIds = new Set();
  const responseIds = new Set();
  let callCount = 0;
  let responseCount = 0;
  let duplicateCallIds = 0;
  let duplicateResponseIds = 0;
  let responsesWithoutCall = 0;
  let nameMismatches = 0;
  let mixedResponseContents = 0;

  for (const content of contents) {
    const parts = Array.isArray(content?.parts) ? content.parts : [];
    const hasResponse = parts.some(part => part?.functionResponse);
    if (hasResponse && parts.some(part => part?.functionCall || part?.text)) mixedResponseContents++;

    for (const part of parts) {
      if (part?.functionCall) {
        callCount++;
        const { id, name } = part.functionCall;
        if (callIds.has(id)) duplicateCallIds++;
        callIds.add(id);
        seenCallNames.set(id, name);
      }
      if (part?.functionResponse) {
        responseCount++;
        const { id, name } = part.functionResponse;
        if (responseIds.has(id)) duplicateResponseIds++;
        responseIds.add(id);
        if (!seenCallNames.has(id)) responsesWithoutCall++;
        else if (seenCallNames.get(id) !== name) nameMismatches++;
      }
    }
  }

  const callsWithoutResponse = [...callIds].filter(id => !responseIds.has(id)).length;
  const roleSequence = contents.map(content => content.role === GEMINI_ROLE.MODEL ? "m" : "u").join("");
  console.info(
    `[AG_PAYLOAD] contents=${contents.length} roles=${roleSequence} calls=${callCount} responses=${responseCount} ` +
    `calls_without_response=${callsWithoutResponse} responses_without_call=${responsesWithoutCall} ` +
    `duplicate_call_ids=${duplicateCallIds} duplicate_response_ids=${duplicateResponseIds} ` +
    `name_mismatches=${nameMismatches} mixed_response_contents=${mixedResponseContents} ` +
    `stripped_reasoning_messages=${strippedReasoningMessages} stripped_progress_messages=${strippedProgressMessages} ` +
    `summarized_tool_rounds=${summarizedRounds} ` +
    `summarized_tool_calls=${summarizedCalls}`
  );
}

// Core: Convert OpenAI request to Gemini format (base for all variants)
function openaiToGeminiBase(model, body, stream, signature = DEFAULT_THINKING_AG_SIGNATURE) {
  const result = {
    model: model,
    contents: [],
    generationConfig: {},
    safetySettings: DEFAULT_SAFETY_SETTINGS
  };

  // Generation config
  if (body.temperature !== undefined) {
    result.generationConfig.temperature = body.temperature;
  }
  if (body.top_p !== undefined) {
    result.generationConfig.topP = body.top_p;
  }
  if (body.top_k !== undefined) {
    result.generationConfig.topK = body.top_k;
  }
  if (body.max_tokens !== undefined) {
    result.generationConfig.maxOutputTokens = body.max_tokens;
  }

  // Build tool_call_id -> name map
  const tcID2Name = {};
  if (body.messages && Array.isArray(body.messages)) {
    for (const msg of body.messages) {
      if (msg.role === ROLE.ASSISTANT && msg.tool_calls) {
        for (const tc of msg.tool_calls) {
          if (tc.type === OPENAI_BLOCK.FUNCTION && tc.id && tc.function?.name) {
            tcID2Name[tc.id] = tc.function.name;
          }
        }
      }
    }
  }

  // Build tool responses cache
  const toolResponses = {};
  if (body.messages && Array.isArray(body.messages)) {
    for (const msg of body.messages) {
      if (msg.role === ROLE.TOOL && msg.tool_call_id) {
        toolResponses[msg.tool_call_id] = msg.content;
      }
    }
  }

  // Convert messages
  if (body.messages && Array.isArray(body.messages)) {
    for (let i = 0; i < body.messages.length; i++) {
      const msg = body.messages[i];
      const role = msg.role;
      const content = msg.content;

      if (role === ROLE.SYSTEM && body.messages.length > 1) {
        result.systemInstruction = {
          role: GEMINI_ROLE.USER,
          parts: [{ text: typeof content === "string" ? content : extractTextContent(content) }]
        };
      } else if (role === ROLE.USER || (role === ROLE.SYSTEM && body.messages.length === 1)) {
        const parts = convertOpenAIContentToParts(content);
        if (parts.length > 0) {
          result.contents.push({ role: GEMINI_ROLE.USER, parts });
        }
      } else if (role === ROLE.ASSISTANT) {
        const parts = [];

        // Thinking/reasoning → thought part with signature
        if (msg.reasoning_content) {
          parts.push({
            thought: true,
            text: msg.reasoning_content
          });
          parts.push({
            thoughtSignature: signature,
            text: ""
          });
        }

        if (content) {
          const text = typeof content === "string" ? content : extractTextContent(content);
          if (text) {
            parts.push({ text });
          }
        }

        if (msg.tool_calls && Array.isArray(msg.tool_calls)) {
          const toolCallIds = [];
          for (const tc of msg.tool_calls) {
            if (tc.type !== OPENAI_BLOCK.FUNCTION) continue;

            const args = tryParseJSON(tc.function?.arguments || "{}");
            parts.push({
              thoughtSignature: signature,
              functionCall: {
                id: tc.id,
                name: sanitizeGeminiFunctionName(tc.function.name),
                args: args
              }
            });
            toolCallIds.push(tc.id);
          }

          if (parts.length > 0) {
            result.contents.push({ role: GEMINI_ROLE.MODEL, parts });
          }

          // Check if there are actual tool responses in the next messages
          const hasActualResponses = toolCallIds.some(fid => Object.hasOwn(toolResponses, fid));

          if (hasActualResponses) {
            const toolParts = [];
            for (const fid of toolCallIds) {
              if (!Object.hasOwn(toolResponses, fid)) continue;

              let name = tcID2Name[fid];
              if (!name) {
                const idParts = fid.split("-");
                if (idParts.length > 2) {
                  name = idParts.slice(0, -2).join("-");
                } else {
                  name = fid;
                }
              }

              let resp = toolResponses[fid];
              let parsedResp = tryParseJSON(resp);
              if (parsedResp === null) {
                parsedResp = { result: resp };
              } else if (typeof parsedResp !== "object") {
                parsedResp = { result: parsedResp };
              }

              toolParts.push({
                functionResponse: {
                  id: fid,
                  name: sanitizeGeminiFunctionName(name),
                  response: { result: parsedResp }
                }
              });
            }
            if (toolParts.length > 0) {
              result.contents.push({ role: GEMINI_ROLE.USER, parts: toolParts });
            }
          }
        } else if (parts.length > 0) {
          result.contents.push({ role: GEMINI_ROLE.MODEL, parts });
        }
      }
    }
  }

  // Convert tools
  if (body.tools && Array.isArray(body.tools) && body.tools.length > 0) {
    const functionDeclarations = [];
    for (const t of body.tools) {
      // Check if already in Anthropic/Claude format (no type field, direct name/description/input_schema)
      if (t.name && t.input_schema) {
        const cleanedSchema = cleanJSONSchemaForAntigravity(structuredClone(t.input_schema || { type: "object", properties: {} }));
        functionDeclarations.push({
          name: sanitizeGeminiFunctionName(t.name),
          description: t.description || "",
          parameters: cleanedSchema
        });
      }
      // OpenAI format
      else if (t.type === OPENAI_BLOCK.FUNCTION && t.function) {
        const fn = t.function;
        const cleanedSchema = cleanJSONSchemaForAntigravity(structuredClone(fn.parameters || { type: "object", properties: {} }));
        functionDeclarations.push({
          name: sanitizeGeminiFunctionName(fn.name),
          description: fn.description || "",
          parameters: cleanedSchema
        });
      }
    }

    if (functionDeclarations.length > 0) {
      result.tools = [{ functionDeclarations }];
    }
  }

  result.contents = normalizeGeminiContents(result.contents);
  return result;
}

// OpenAI -> Gemini (standard API)
export function openaiToGeminiRequest(model, body, stream) {
  return openaiToGeminiBase(model, body, stream);
}

// OpenAI -> Gemini CLI (Cloud Code Assist)
export function openaiToGeminiCLIRequest(model, body, stream) {
  const gemini = openaiToGeminiBase(model, body, stream, DEFAULT_THINKING_GEMINI_CLI_SIGNATURE);
  // Thinking is normalized centrally by applyThinking (thinkingUnified.js) after translation.

  // Clean schema for tools
  if (gemini.tools?.[0]?.functionDeclarations) {
    for (const fn of gemini.tools[0].functionDeclarations) {
      if (fn.parameters) {
        const cleanedSchema = cleanJSONSchemaForAntigravity(fn.parameters);
        fn.parameters = cleanedSchema;
        // if (isClaude) {
        //   fn.parameters = cleanedSchema;
        // } else {
        //   fn.parametersJsonSchema = cleanedSchema;
        //   delete fn.parameters;
        // }
      }
    }
  }

  return gemini;
}

// Wrap Gemini CLI format in Cloud Code wrapper
function wrapInCloudCodeEnvelope(model, geminiCLI, credentials = null, isAntigravity = false) {
  const projectId = credentials?.projectId || generateProjectId();

  const envelope = {
    project: projectId,
    model: model,
    userAgent: isAntigravity ? "antigravity" : "gemini-cli",
    requestId: isAntigravity ? `agent-${generateUUID()}` : generateRequestId(),
    request: {
      sessionId: toNumericSessionId(credentials?._clientSessionId) || (isAntigravity ? deriveSessionId(credentials?.email || credentials?.connectionId) : generateSessionId()),
      contents: geminiCLI.contents,
      systemInstruction: geminiCLI.systemInstruction,
      generationConfig: geminiCLI.generationConfig,
      tools: geminiCLI.tools,
    }
  };

  // Antigravity specific fields
  if (isAntigravity) {
    envelope.requestType = "agent";
  } else {
    // Keep safetySettings for Gemini CLI
    envelope.request.safetySettings = geminiCLI.safetySettings;
  }

  if (geminiCLI.tools?.length > 0) {
    envelope.request.toolConfig = {
      functionCallingConfig: { mode: "VALIDATED" }
    };
  }

  return envelope;
}

// Wrap Claude format in Cloud Code envelope for Antigravity
function wrapInCloudCodeEnvelopeForClaude(model, claudeRequest, credentials = null, signature = DEFAULT_THINKING_AG_SIGNATURE) {
  const projectId = credentials?.projectId || generateProjectId();

  const envelope = {
    project: projectId,
    model: model,
    userAgent: "antigravity",
    requestId: `agent-${generateUUID()}`,
    requestType: "agent",
    request: {
      sessionId: toNumericSessionId(credentials?._clientSessionId) || deriveSessionId(credentials?.email || credentials?.connectionId),
      contents: [],
      generationConfig: {
        temperature: claudeRequest.temperature || 1,
        maxOutputTokens: claudeRequest.max_tokens || 4096
      }
    }
  };

  // Build tool_use id -> name map so functionResponse can use the correct name
  const toolUseIdToName = {};
  if (claudeRequest.messages && Array.isArray(claudeRequest.messages)) {
    for (const msg of claudeRequest.messages) {
      if (Array.isArray(msg.content)) {
        for (const block of msg.content) {
          if (block.type === CLAUDE_BLOCK.TOOL_USE && block.id && block.name) {
            toolUseIdToName[block.id] = block.name;
          }
        }
      }
    }
  }

  // Convert Claude messages to Gemini contents
  if (claudeRequest.messages && Array.isArray(claudeRequest.messages)) {
    for (const msg of claudeRequest.messages) {
      const parts = [];

      if (Array.isArray(msg.content)) {
        for (const block of msg.content) {
          if (block.type === CLAUDE_BLOCK.TEXT) {
            parts.push({ text: block.text });
          } else if (block.type === CLAUDE_BLOCK.TOOL_USE) {
            parts.push({
              thoughtSignature: signature,
              functionCall: {
                id: block.id,
                name: sanitizeGeminiFunctionName(block.name),
                args: block.input || {}
              }
            });
          } else if (block.type === CLAUDE_BLOCK.TOOL_RESULT) {
            let content = block.content;
            if (Array.isArray(content)) {
              content = content.map(c => c.type === CLAUDE_BLOCK.TEXT ? c.text : JSON.stringify(c)).join("\n");
            }
            // Resolve the original tool name from the id — Gemini requires it to match the functionCall name
            const resolvedName = toolUseIdToName[block.tool_use_id]
              ? sanitizeGeminiFunctionName(toolUseIdToName[block.tool_use_id])
              : "tool";
            parts.push({
              functionResponse: {
                id: block.tool_use_id,
                name: resolvedName,
                response: { result: tryParseJSON(content) || content }
              }
            });
          }
        }
      } else if (typeof msg.content === "string") {
        parts.push({ text: msg.content });
      }

      if (parts.length > 0) {
        envelope.request.contents.push({
          role: msg.role === ROLE.ASSISTANT ? GEMINI_ROLE.MODEL : GEMINI_ROLE.USER,
          parts
        });
      }
    }
  }

  // Convert Claude tools to Gemini functionDeclarations
  if (claudeRequest.tools && Array.isArray(claudeRequest.tools)) {
    const functionDeclarations = [];
    for (const tool of claudeRequest.tools) {
      if (tool.name && tool.input_schema) {
        const cleanedSchema = cleanJSONSchemaForAntigravity(tool.input_schema);
        functionDeclarations.push({
          name: sanitizeGeminiFunctionName(tool.name),
          description: tool.description || "",
          parameters: cleanedSchema
        });
      }
    }
    if (functionDeclarations.length > 0) {
      envelope.request.tools = [{ functionDeclarations }];
      envelope.request.toolConfig = {
        functionCallingConfig: { mode: "VALIDATED" }
      };
    }
  }

  const systemParts = [];
  // Merge user system prompt from claudeRequest
  if (claudeRequest.system) {
    if (Array.isArray(claudeRequest.system)) {
      for (const block of claudeRequest.system) {
        if (block.text) systemParts.push({ text: block.text });
      }
    } else if (typeof claudeRequest.system === "string") {
      systemParts.push({ text: claudeRequest.system });
    }
  }

  if (systemParts.length > 0) {
    envelope.request.systemInstruction = { role: GEMINI_ROLE.USER, parts: systemParts };
  }

  envelope.request.contents = normalizeGeminiContents(envelope.request.contents);
  return envelope;
}

// Detect if model should use Claude backend in Antigravity
// Claude models have specific ID patterns — more reliable than caps at routing level
function isClaudeModel(model) {
  return model.toLowerCase().includes("claude");
}

// OpenAI -> Antigravity (Sandbox Cloud Code with wrapper)
export function openaiToAntigravityRequest(model, body, stream, credentials = null) {
  if (isClaudeModel(model)) {
    const claudeRequest = openaiToClaudeRequestForAntigravity(model, body, stream);
    return wrapInCloudCodeEnvelopeForClaude(model, claudeRequest, credentials);
  }

  const { sanitizedMessages: progressSanitizedMessages, strippedProgressMessages } = stripInjectedZCodeProgressFromHistory(
    body.messages
  );
  const { compactedMessages, summarizedRounds, summarizedCalls } = compactCompletedOpenAIToolHistory(
    progressSanitizedMessages
  );
  const { sanitizedMessages, strippedMessages } = stripOpenAIReasoningForAntigravity(compactedMessages);
  const compactedBody = {
    ...body,
    messages: sanitizedMessages,
  };
  const geminiCLI = openaiToGeminiCLIRequest(model, compactedBody, stream);
  const envelope = wrapInCloudCodeEnvelope(model, geminiCLI, credentials, true);
  logAntigravityPayloadStructure(
    envelope,
    body.messages?.length || 0,
    strippedMessages,
    strippedProgressMessages,
    summarizedRounds,
    summarizedCalls
  );
  return envelope;
}

// Register
register(FORMATS.OPENAI, FORMATS.GEMINI, openaiToGeminiRequest, null);
register(FORMATS.OPENAI, FORMATS.GEMINI_CLI, (model, body, stream, credentials) => wrapInCloudCodeEnvelope(model, openaiToGeminiCLIRequest(model, body, stream), credentials), null);
register(FORMATS.OPENAI, FORMATS.ANTIGRAVITY, openaiToAntigravityRequest, null);
