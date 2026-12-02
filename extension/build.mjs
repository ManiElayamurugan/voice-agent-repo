// Build: compile src/*.ts -> dist/*.js and copy static/ -> dist/.
// Load the unpacked extension from the dist/ folder.
import { cpSync, rmSync, mkdirSync, watch } from "node:fs";
import { execSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = dirname(fileURLToPath(import.meta.url));
const dist = join(root, "dist");
const tsc = join(root, "node_modules", "typescript", "bin", "tsc");

function build() {
  rmSync(dist, { recursive: true, force: true });
  mkdirSync(dist, { recursive: true });
  cpSync(join(root, "static"), dist, { recursive: true });
  execSync(`node "${tsc}" -p "${join(root, "tsconfig.json")}"`, { stdio: "inherit" });
  console.log(`Built extension -> ${dist}`);
}

build();

if (process.argv.includes("--watch")) {
  let timer;
  const rebuild = () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      try { build(); } catch { /* tsc already printed errors */ }
    }, 200);
  };
  watch(join(root, "src"), { recursive: true }, rebuild);
  watch(join(root, "static"), { recursive: true }, rebuild);
  console.log("Watching for changes…");
}
