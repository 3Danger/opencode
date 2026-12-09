import { Duration } from "effect"
import { ai, type VideoModel } from "../src/effect.js"
import { OpenAI } from "../src/providers/openai.js"
import type { RequestTimeout } from "../src/index.js"
import { PromiseAPI } from "./lib/promise-api.js"

// The Effect API takes any `Duration.Input` for a time option; the Promise API takes the same options in milliseconds.

declare const video: VideoModel
const model = OpenAI.openai({ apiKey: "test" }).model("gpt-4.1-mini", { api: "chat-completions" })

void ai.video.generate(
  { model: video, prompt: "A kitten" },
  { poll: { interval: Duration.seconds(5), timeout: 60_000 } },
)
void ai.video.generate({ model: video, prompt: "A kitten" }, { poll: { interval: "5 seconds" } })
void ai.request({ model, prompt: "Hello", http: { timeout: Duration.minutes(1) } })
void ai.request({ model, prompt: "Hello", http: { timeout: { headers: "30 seconds", chunk: 60_000, total: false } } })

void PromiseAPI.ai.video.generate({ model: video, prompt: "A kitten" }, { poll: { interval: 5_000, timeout: 60_000 } })
void PromiseAPI.ai.request({ model, prompt: "Hello", http: { timeout: { headers: 30_000 } } })
void PromiseAPI.ai.generate({ model, prompt: "Hello", http: { timeout: 60_000 } })
// @ts-expect-error The Promise API takes HTTP time limits in milliseconds.
void PromiseAPI.ai.generate({ model, prompt: "Hello", http: { timeout: Duration.minutes(1) } })
// @ts-expect-error The Promise API takes HTTP time limits in milliseconds.
void PromiseAPI.ai.request({ model, prompt: "Hello", http: { timeout: { headers: "30 seconds" } } })
void PromiseAPI.ai.video.generate({
  model: video,
  prompt: "A kitten",
  // @ts-expect-error The Promise API takes HTTP time limits in milliseconds.
  http: { timeout: { chunk: Duration.seconds(5) } },
})
// @ts-expect-error A Promise `RequestTimeout` is milliseconds.
export const promiseTimeout: RequestTimeout = { total: Duration.seconds(5) }
// @ts-expect-error The Promise API polls in milliseconds.
void PromiseAPI.ai.video.generate({ model: video, prompt: "A kitten" }, { poll: { interval: Duration.seconds(5) } })
