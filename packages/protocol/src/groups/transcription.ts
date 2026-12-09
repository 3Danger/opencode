import { Model } from "@opencode/schema/model"
import { Schema } from "effect"
import { HttpApiEndpoint, HttpApiGroup, OpenApi } from "effect/http-api"
import { LocationQuery, locationQueryOpenApi } from "./location.js"
import {
  InvalidRequestError,
  LocationNotFoundError,
  ModelNotFoundError,
  ProviderNotFoundError,
  ProviderRequestError,
  ServiceUnavailableError,
  UnsupportedModelError,
} from "../errors.js"

const errors = [
  InvalidRequestError,
  ProviderNotFoundError,
  ModelNotFoundError,
  UnsupportedModelError,
  ProviderRequestError,
  ServiceUnavailableError,
  LocationNotFoundError,
]

const TranscriptSegment = Schema.Struct({
  text: Schema.String,
  startSeconds: Schema.Number,
  endSeconds: Schema.Number,
  speaker: Schema.optional(Schema.String),
}).annotate({ identifier: "Transcription.Segment" })

const TranscriptWord = Schema.Struct({
  text: Schema.String,
  startSeconds: Schema.Number,
  endSeconds: Schema.Number,
  speaker: Schema.optional(Schema.String),
  confidence: Schema.optional(Schema.Number),
}).annotate({ identifier: "Transcription.Word" })

const Request = Schema.Struct({
  model: Model.Ref,
  audio: Schema.Struct({
    data: Schema.String.annotate({ description: "Base64 audio bytes." }),
    mime: Schema.String.annotate({ description: "Audio MIME type, such as audio/wav." }),
  }),
  language: Schema.optional(Schema.String),
  prompt: Schema.optional(Schema.String),
  timestamps: Schema.optional(Schema.Literals(["none", "segment", "word"])),
  diarize: Schema.optional(Schema.Boolean),
  speakers: Schema.optional(Schema.Int),
}).annotate({ identifier: "TranscriptionRequest" })

const Response = Schema.Struct({
  data: Schema.Struct({
    text: Schema.String,
    segments: Schema.optional(Schema.Array(TranscriptSegment)),
    words: Schema.optional(Schema.Array(TranscriptWord)),
    language: Schema.optional(Schema.String),
    durationSeconds: Schema.optional(Schema.Number),
    usage: Schema.optional(
      Schema.Struct({
        seconds: Schema.optional(Schema.Number),
        costUsd: Schema.optional(Schema.Number),
      }),
    ),
  }),
}).annotate({ identifier: "TranscriptionResponse" })

export const TranscriptionGroup = HttpApiGroup.make("server.transcription").add(
  HttpApiEndpoint.post("transcription.create", "/api/experimental/transcription", {
    query: LocationQuery,
    payload: Request,
    success: Response,
    error: errors,
  })
    .annotateMerge(locationQueryOpenApi)
    .annotateMerge(
      OpenApi.annotations({
        identifier: "experimental.transcription.create",
        summary: "Transcribe audio",
        description:
          "Transcribe one audio clip with a transcription model using the server's provider credentials. Stateless: nothing is stored.",
      }),
    ),
)
