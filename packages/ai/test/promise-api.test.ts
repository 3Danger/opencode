import { describe, expect, test } from "bun:test"
import { ChatCompletions } from "@opencode/ai/apis"
import { Api, ai, Message, Provider, StreamEvent, type LLMRequest } from "@opencode/ai"
import { sseEvents } from "./lib/sse.js"

const finished = new Response(
  sseEvents({ choices: [{ delta: { content: "Hi" } }] }, { choices: [{ delta: {}, finish_reason: "stop" }] }),
  { headers: { "content-type": "text/event-stream" } },
)

const host = Provider.make({
  id: "my-host",
  baseURL: "https://llm.test/v1",
  auth: Provider.apiKey("MY_HOST_API_KEY"),
  apis: { language: ChatCompletions },
})

const custom = (stream: Api.StreamFunction) =>
  Provider.make({ id: "custom", apis: { language: Api.make({ name: "custom", kind: "language", stream }) } })().model(
    "m1",
  )

describe("custom providers from the Promise entry", () => {
  test("serve a built-in API on the caller's host, with onPayload replacing its body", async () => {
    const seen: Array<unknown> = []
    const text = await ai.text(
      { model: host({ apiKey: "secret" }).model("my-model"), prompt: "Hello" },
      {
        onPayload: (payload, model) => ({ ...(payload as object), user: model.id }),
        middleware: async (request) => {
          seen.push(request.url, request.headers.get("authorization"), (await request.json()).user)
          return finished.clone()
        },
      },
    )
    expect(text).toBe("Hi")
    expect(seen).toEqual(["https://llm.test/v1/chat/completions", "Bearer secret", "my-model"])
  })

  test("hand an Api.make function a normalized request, its fetch, wrap and payload", async () => {
    const seen: Array<unknown> = []
    const own: Api.Fetch = async (input) => {
      seen.push(`own ${String(input)}`)
      return new Response("own")
    }
    const model = custom(async function* (request, context) {
      seen.push(request, context.payload({ messages: request.messages.length }))
      const fetched = await context.fetch("https://custom.test/answer", { method: "POST" })
      const wrapped = await context.wrap(own)("https://own.test/send", { method: "POST", body: "{}" })
      yield StreamEvent.textDelta({ id: "text-0", text: `${await fetched.text()} ${await wrapped.text()}` })
      yield StreamEvent.toolCallText({ id: "c2", name: "crm_lookup", input: '{"q":1}' })
      yield StreamEvent.finish({ reason: "tool-calls" })
    })
    const response = await ai.generate(
      {
        model,
        messages: [
          Message.user("hi"),
          Message.system("Be <brief>"),
          Message.tools({ add: [{ name: "late", description: "Late", inputSchema: { type: "object" } }] }),
          Message.assistant([{ type: "tool-call", id: "c1", name: "lookup", namespace: "crm", input: {} }]),
          Message.tool({ id: "c1", name: "lookup", namespace: "crm", result: "ok" }),
        ],
        tools: [
          { type: "namespace", name: "crm", tools: [{ name: "lookup", description: "Look up", inputSchema: {} }] },
        ],
        toolChoice: { type: "tool", name: "crm.lookup" },
        // The request's `fetch` answers `context.fetch` but never replaces the function's own.
        http: { fetch: async () => new Response("fetched") },
      },
      {
        onPayload: (payload) => ({ ...(payload as object), replaced: true }),
        middleware: async (request, next) => {
          seen.push(`middleware ${request.url}`)
          return next(request)
        },
      },
    )
    expect(response.message.content).toMatchObject([
      { type: "text", text: "fetched own" },
      { type: "tool-call", id: "c2", name: "crm_lookup", input: { q: 1 } },
    ])
    const request = seen[0] as LLMRequest
    expect(seen.slice(1)).toEqual([
      { messages: 4, replaced: true },
      "middleware https://custom.test/answer",
      "middleware https://own.test/send",
      "own https://own.test/send",
    ])
    expect(request.tools.map((tool) => tool.name)).toEqual(["crm_lookup", "late"])
    expect(request.toolChoice).toEqual({ type: "tool", name: "crm_lookup" })
    expect(request.messages.map((message) => message.role)).toEqual(["user", "user", "assistant", "tool"])
    expect(request.messages[1]!.content).toEqual([
      { type: "text", text: "<system-update>\nBe &lt;brief&gt;\n</system-update>" },
    ])
    expect(request.messages[2]!.content[0]).toMatchObject({ type: "tool-call", name: "crm_lookup" })
    expect(request.messages[3]!.content[0]).toMatchObject({ type: "tool-result", name: "crm_lookup" })
  })

  test("fail an Api.make call with its classified HTTP failure or what it throws, as an AIError", async () => {
    const limited = custom(async function* (_request, context) {
      await context.fetch("https://custom.test")
      yield StreamEvent.finish({ reason: "stop" })
    })
    const body = JSON.stringify({ error: { message: "Slow down" } })
    await expect(
      ai.text(
        { model: limited, prompt: "hi" },
        { middleware: async () => new Response(body, { status: 429, headers: { "retry-after": "2" } }) },
      ),
    ).rejects.toMatchObject({ reason: { _tag: "RateLimit", message: "Slow down", retryAfterMs: 2000 } })
    // oxlint-disable-next-line require-yield
    const throwing = custom(async function* () {
      throw new Error("boom")
    })
    await expect(ai.text({ model: throwing, prompt: "hi" })).rejects.toMatchObject({
      reason: { _tag: "UnknownProvider", message: "boom" },
    })
  })
})
