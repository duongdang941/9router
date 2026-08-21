import { FORMATS } from "../translator/formats.js";
import { ROLE } from "../translator/schema/index.js";
import { ZCODE_TOOL_PROGRESS_INTERVAL } from "../config/zcodeToolProgress.js";

function isFinalAssistantMessage(message) {
  if (message?.role !== ROLE.ASSISTANT || Array.isArray(message.tool_calls) && message.tool_calls.length > 0) {
    return false;
  }

  if (typeof message.content === "string") return message.content.trim().length > 0;
  return Array.isArray(message.content) && message.content.length > 0;
}

/**
 * Count tool calls that have completed after the last final assistant answer.
 * A completed call must have its matching OpenAI `role: tool` response, so a
 * partially streamed or malformed prior turn never triggers a false update.
 */
export function countCompletedToolCallsSinceLastFinalAnswer(messages) {
  if (!Array.isArray(messages)) return 0;

  let startIndex = 0;
  for (let index = messages.length - 1; index >= 0; index--) {
    if (isFinalAssistantMessage(messages[index])) {
      startIndex = index + 1;
      break;
    }
  }

  const completedToolCallIds = new Set(
    messages
      .slice(startIndex)
      .filter(message => message?.role === ROLE.TOOL && message.tool_call_id)
      .map(message => message.tool_call_id)
  );

  return messages
    .slice(startIndex)
    .filter(message => message?.role === ROLE.ASSISTANT && Array.isArray(message.tool_calls))
    .reduce(
      (count, message) => count + message.tool_calls.filter(toolCall => completedToolCallIds.has(toolCall?.id)).length,
      0
    );
}

export function getZCodeToolProgressCount(targetFormat, sourceFormat, messages) {
  if (targetFormat !== FORMATS.ANTIGRAVITY || sourceFormat !== FORMATS.OPENAI) return 0;

  const completedToolCallCount = countCompletedToolCallsSinceLastFinalAnswer(messages);
  return completedToolCallCount > 0 && completedToolCallCount % ZCODE_TOOL_PROGRESS_INTERVAL === 0
    ? completedToolCallCount
    : 0;
}
