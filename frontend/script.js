/**
 * ShopFloor AI Assistant - Frontend Client
 * Handles user interactions, API requests to the FastAPI backend,
 * and rendering of answers with source document citations.
 */

const API_BASE_URL = "http://localhost:8000";

const chatMessages = document.getElementById("chat-messages");
const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");

// Prevent duplicate submissions while a request is processing
let isProcessing = false;

/**
 * Appends a message to the chat interface.
 * @param {string} role - 'user' or 'assistant'
 * @param {string} text - Message text
 * @param {Array} sources - Optional array of source-document/page objects
 */
function appendMessage(role, text, sources = []) {
  const messageDiv = document.createElement("div");
  messageDiv.className = `message ${role}-message`;

  const contentDiv = document.createElement("div");
  contentDiv.className = "message-content";

  const paragraph = document.createElement("p");
  paragraph.textContent = text;
  contentDiv.appendChild(paragraph);

  if (sources && sources.length > 0) {
    const sourcesDiv = document.createElement("div");
    sourcesDiv.className = "sources-container";
    sourcesDiv.innerHTML = "<strong>Sources:</strong> ";

    sources.forEach((source) => {
      // Backend returns { source_document, page_number }
      const doc = source.source_document || source.document || "unknown";
      const page = source.page_number || source.page || "?";
      const tag = document.createElement("span");
      tag.className = "source-tag";
      tag.textContent = `${doc} (p. ${page})`;
      sourcesDiv.appendChild(tag);
    });

    contentDiv.appendChild(sourcesDiv);
  }

  messageDiv.appendChild(contentDiv);
  chatMessages.appendChild(messageDiv);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

/**
 * Shows a loading indicator by disabling inputs and showing a placeholder.
 */
function startLoading() {
  isProcessing = true;
  questionInput.disabled = true;
  sendBtn.disabled = true;
  sendBtn.textContent = "Thinking...";
}

/**
 * Re-enable inputs and reset the submit button.
 */
function stopLoading() {
  isProcessing = false;
  questionInput.disabled = false;
  sendBtn.disabled = false;
  sendBtn.textContent = "Ask";
  questionInput.focus();
}

// ---------------------------------------------------------------------------
// Greeting handling (frontend-only; never calls the RAG pipeline/Gemini API).
// Exact-match only, so normal manufacturing questions are never mistaken for
// greetings.
// ---------------------------------------------------------------------------

const GREETINGS = new Set([
  "hi",
  "hello",
  "hey",
  "good morning",
  "good afternoon",
  "good evening",
]);

/**
 * Returns true only if the trimmed input is exactly a greeting word/phrase.
 * @param {string} text - The raw user input
 * @returns {boolean} True if the input is a greeting
 */
function isGreeting(text) {
  return GREETINGS.has(text.trim().toLowerCase());
}

/**
 * Replies to a greeting locally, without contacting the backend.
 */
function replyToGreeting() {
  appendMessage(
    "assistant",
    "Hello! I'm your ShopFloor Assistant. Ask me anything about machine " +
      "maintenance, quality inspection SOPs, or plant safety procedures, and " +
      "I'll answer directly from your verified documents."
  );
}

/**
 * Submits a question to the backend /api/ask endpoint.
 * @param {string} question - The user's question text
 */
async function askQuestion(question) {
  startLoading();

  // Abort the request after 240 seconds to avoid hanging forever
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 240000);

  try {
    const response = await fetch(`${API_BASE_URL}/api/ask`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ question }),
      signal: controller.signal,
    });

    clearTimeout(timeoutId);

    if (!response.ok) {
      // Handle HTTP 503 or other errors
      const errorData = await response.json().catch(() => ({}));
      const status = response.status;

      if (status === 503) {
        // Application not ready or Gemini API issue
        appendMessage(
          "assistant",
          errorData.detail ||
            "Service unavailable. The application may still be loading " +
            "or the Gemini API quota has been exhausted. Please try again shortly."
        );
      } else if (status === 400) {
        // Empty question
        appendMessage("assistant", errorData.detail || "Question cannot be empty.");
      } else {
        // Other HTTP error
        appendMessage(
          "assistant",
          `Error ${status}: ${
            errorData.detail || "An error occurred while processing your question."
          }`
        );
      }
      return;
    }

    const data = await response.json();
    const { answer, sources } = data;

    // Handle the "documents do not contain this information" response
    if (answer && answer.includes("do not contain this information")) {
      appendMessage("assistant", answer);
      return;
    }

    appendMessage("assistant", answer, sources);
  } catch (error) {
    clearTimeout(timeoutId);
    // Network failure, timeout, or other fetch error
    if (error.name === "AbortError") {
      appendMessage(
        "assistant",
        "The request timed out. The server took too long to respond. " +
          "Please try again shortly."
      );
    } else {
      appendMessage(
        "assistant",
        "Could not connect to the backend server. " +
          "Please verify that FastAPI is running and you have network access."
      );
    }
    console.error("Fetch error:", error);
  } finally {
    stopLoading();
  }
}

/**
 * Handles the question submission event.
 * Prevents duplicate submissions while a request is processing.
 */
async function handleSubmit(event) {
  event.preventDefault();
  const query = questionInput.value.trim();

  if (!query) return;
  if (isProcessing) return; // prevent duplicate submission

  // Append user message and reset input
  appendMessage("user", query);
  questionInput.value = "";

  // Greetings are answered locally, without calling the backend.
  if (isGreeting(query)) {
    replyToGreeting();
    return;
  }

  await askQuestion(query);
}

// Allow pressing Enter to submit the question
questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    // If Shift+Enter, just insert a newline; otherwise submit
    if (!event.shiftKey) {
      event.preventDefault();
      handleSubmit(event);
    }
  }
});

// Bind submission event listener
chatForm.addEventListener("submit", handleSubmit);
