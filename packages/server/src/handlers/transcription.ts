import { Generate } from "@opencode/core/generate"
import { Effect } from "effect"
import { HttpApiBuilder } from "effect/http-api"
import { Api } from "../api"
import { locationErrors } from "../location"
import { generateError } from "./generate"

export const TranscriptionHandler = HttpApiBuilder.group(Api, "server.transcription", (handlers) =>
  Effect.gen(function* () {
    const create = Effect.fn("server.transcription.create")(
      function* (request: { readonly payload: Generate.TranscriptionInput }) {
        const generate = yield* Generate.Service
        return { data: yield* generate.transcription(request.payload).pipe(Effect.mapError(generateError)) }
      },
      locationErrors,
    )
    return handlers.handle("transcription.create", create)
  }),
)
