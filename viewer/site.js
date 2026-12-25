import { ExtSplats, SplatMesh } from "@sparkjsdev/spark";

export async function loadOnline() {
  const {resources, count} = JSON.parse(document.getElementById("pose").textContent);
  const total = resources.reduce((sum, part) => sum + part.size, 0);
  const status = document.getElementById("loading-status");
  const bar = document.querySelector("progress");
  let received = 0;
  const controller = new AbortController();
  async function load({file, size, raw}) {
    const response = await fetch(file, {signal: controller.signal});
    if (!response.ok) throw new Error(file + " HTTP " + response.status);
    let length = 0;
    const progress = new TransformStream({
      transform(chunk, sink) {
        received += chunk.byteLength;
        length += chunk.byteLength;
        bar.value = received / total;
        status.textContent = received < total
          ? "正在载入 3D 模型 · " + Math.floor(100 * received / total) + "%"
          : "正在绘制肖像…";
        sink.enqueue(chunk);
      }
    });
    const decoded = response.body.pipeThrough(progress).pipeThrough(new DecompressionStream("gzip"));
    const data = await new Response(decoded).arrayBuffer();
    if (length !== size || data.byteLength !== raw) throw new Error("Incomplete buffer: " + file);
    return new Uint32Array(data);
  }
  try {
    const [points, color, sh1, sh2, sh3a, sh3b] = await Promise.all(resources.map(load));
    const extSplats = new ExtSplats({
      numSplats: count, extArrays: [points, color], extra: {sh1, sh2, sh3a, sh3b}
    });
    if (extSplats.numSplats !== count) throw new Error("Unexpected splat count");
    return new SplatMesh({extSplats});
  } catch (error) {
    controller.abort();
    throw error;
  }
}

export function showScene() {
  if (document.documentElement.classList.contains("loading")) {
    document.documentElement.classList.remove("loading");
    document.getElementById("splash").hidden = true;
  }
}

export function showFailure() {
  document.documentElement.classList.add("loading");
  document.getElementById("splash").hidden = false;
  document.querySelector("progress").hidden = true;
  document.getElementById("loading-status").textContent = "3D 加载失败，请检查网络或使用支持 WebGL 2 的浏览器。";
  document.getElementById("retry").hidden = false;
}
