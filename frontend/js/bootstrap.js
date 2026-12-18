import { configureApiBase } from "./runtime-config.js";

await configureApiBase();

await import("./app.js");
