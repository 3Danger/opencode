import { expect } from "bun:test"
import { Generate } from "@opencode/core/generate"
import { makeLocationNode } from "@opencode/util/effect/app-node"
import { Effect, Layer } from "effect"
import { tmpdir } from "../../core/test/fixture/tmpdir"
import { it } from "../../core/test/lib/effect"
import { ServerFetch } from "../src/fetch"

const transcription = makeLocationNode({
  service: Generate.Service,
  layer: Layer.succeed(
    Generate.Service,
    Generate.Service.of({
      text: () => Effect.die("unused"),
      transcription: (input) =>
        Effect.succeed({
          text: `heard:${input.audio.mime}`,
          ...(input.language === undefined ? {} : { language: input.language }),
        }),
      image: () => Effect.die("unused"),
      decisions: () => Effect.die("unused"),
      video: {
        start: () => Effect.die("unused"),
        status: () => Effect.die("unused"),
        result: () => Effect.die("unused"),
        cancel: () => Effect.die("unused"),
      },
    }),
  ),
  deps: [],
})

const post = (handler: (request: Request) => Promise<Response>, body: unknown) =>
  Effect.promise(() =>
    handler(
      new Request("http://opencode.local/api/experimental/transcription", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
      }),
    ),
  )

it.live("transcribes with the selected model", () =>
  Effect.gen(function* () {
    const tmp = yield* Effect.acquireDisposable(Effect.promise(() => tmpdir("opencode-transcription-")))
    const handler = yield* ServerFetch.make(
      {
        database: { path: ":memory:" },
        config: { directory: tmp.path },
        fs: { filewatcher: false },
        models: { fetch: false },
      },
      { overrides: [Generate.node.replace(transcription)] },
    )
    const response = yield* post(handler, {
      model: { providerID: "stub", id: "stub" },
      audio: { data: Buffer.from("hello").toString("base64"), mime: "audio/wav" },
      language: "ru",
    })
    expect(response.status).toBe(200)
    expect(yield* Effect.promise(() => response.json())).toEqual({
      data: { text: "heard:audio/wav", language: "ru" },
    })
  }),
)

it.live("rejects a model that is not available", () =>
  Effect.gen(function* () {
    const tmp = yield* Effect.acquireDisposable(Effect.promise(() => tmpdir("opencode-transcription-missing-")))
    const handler = yield* ServerFetch.make({
      database: { path: ":memory:" },
      config: { directory: tmp.path },
      fs: { filewatcher: false },
      models: { fetch: false },
    })
    const response = yield* post(handler, {
      model: { providerID: "nowhere", id: "nothing" },
      audio: { data: Buffer.from("hello").toString("base64"), mime: "audio/wav" },
    })
    expect(response.status).toBe(404)
    expect(yield* Effect.promise(() => response.json())).toMatchObject({ _tag: "ModelNotFoundError" })
  }),
)
