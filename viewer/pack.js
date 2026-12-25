// Build-time only. Use the exact PLY decoder and precision of the offline viewer.
import { ExtSplats } from "@sparkjsdev/spark";

window.packModel = async () => {
  const input = document.querySelector("input").files[0];
  const data = new ExtSplats({fileName: input.name, fileBytes: new Uint8Array(await input.arrayBuffer())});
  await data.initialized;
  const {sh1, sh2, sh3a, sh3b} = data.extra;
  const arrays = [...data.extArrays, sh1, sh2, sh3a, sh3b];
  if (!arrays.every(arr => arr instanceof Uint32Array && arr.length >= data.numSplats)) {
    throw new Error("Expected all Spark buffers including third-order spherical harmonics");
  }
  window.readBuffer = i => new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(new Blob([arrays[i]]));
  });
  return data.numSplats;
};
