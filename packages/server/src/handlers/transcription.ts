import { Generate } from "@opencode/core/generate"
import { Location } from "@opencode/core/location"
import { LocationServiceMap } from "@opencode/core/location-service-map"
import { AbsolutePath } from "@opencode/core/schema"
import { Global } from "@opencode/util/global"
import { Effect } from "effect"
import { HttpApiBuilder } from "effect/http-api"
import { Api } from "../api"
import { locationErrors } from "../location"
import { generateError } from "./generate"

export const TranscriptionHandler = HttpApiBuilder.group(Api, "server.transcription", (handlers) =>
  Effect.gen(function* () {
    const global = yield* Global.Service
    const locations = yield* LocationServiceMap.Service
    const services = locations.get(Location.Ref.make({ directory: AbsolutePath.make(global.config) }))
    const create = Effect.fn("server.transcription.create")(
      function* (request: { readonly payload: Generate.TranscriptionInput }) {
        const generate = yield* Generate.Service
        return { data: yield* generate.transcription(request.payload).pipe(Effect.mapError(generateError)) }
      },
      Effect.provide(services),
      locationErrors,
    )
    return handlers.handle("transcription.create", create)
  }),
)
