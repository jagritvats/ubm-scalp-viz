import { copyFileSync, mkdirSync, readdirSync, rmSync } from 'node:fs';
import { join, resolve } from 'node:path';

const srcDir = resolve('node_modules/onnxruntime-web/dist');
const dstDir = resolve('public/ort');
rmSync(dstDir, { recursive: true, force: true });
mkdirSync(dstDir, { recursive: true });

for (const name of readdirSync(srcDir)) {
  if (name.startsWith('ort-wasm-') && (name.endsWith('.wasm') || name.endsWith('.mjs'))) {
    copyFileSync(join(srcDir, name), join(dstDir, name));
  }
}
console.log('Synced onnxruntime-web WASM/JSEP runtime assets to public/ort/');
