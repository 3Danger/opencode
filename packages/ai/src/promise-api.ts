export * as Api from "./promise-api.js"

// `Api` for the Promise API: `stream` is an async iterable of events and HTTP goes through `context.fetch`.

export { makePromise as make } from "./custom-api.js"
export type { Fetch, PromiseContext as Context, PromiseStreamFunction as StreamFunction } from "./custom-api.js"
