import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import { loadOnline, showFailure, showScene } from "./site.js";

async function main() {
  const {studio, captureOrbit, center, up, camera, count, halfWidth, halfHeight} =
    JSON.parse(document.getElementById('pose').textContent);
  let bytes;
  if (!__HOSTED__) {
    const encoded = document.getElementById('model');
    const raw = atob(encoded.textContent);
    bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    encoded.remove();
  }
  const scene = new THREE.Scene();
  const renderer = new THREE.WebGLRenderer({alpha:true});
  document.body.prepend(renderer.domElement);
  if (__HOSTED__) {
    renderer.domElement.addEventListener('webglcontextlost', () => {
      renderer.setAnimationLoop(null);
      showFailure();
    });
  }
  const verticalFov = tangent => 2*Math.atan(tangent)*180/Math.PI;
  const view = new THREE.PerspectiveCamera(verticalFov(halfHeight), 1, .005, 100);
  view.up.fromArray(up);
  view.position.fromArray(camera);
  const controls = new OrbitControls(view, renderer.domElement);
  controls.target.fromArray(center);
  const r = view.position.distanceTo(controls.target);
  const frameHeight = 2*r*halfHeight;
  const origin = controls.target.clone();
  const front = view.position.clone().sub(origin).normalize();
  const side = view.up.clone().cross(front).normalize();
  const levelFront = side.clone().cross(view.up).normalize();
  const polar = captureOrbit ? Math.acos(THREE.MathUtils.clamp(front.dot(view.up), -1, 1)) : Math.PI/2;
  let locked = true;
  controls.minDistance = r * .24;
  controls.maxDistance = r * 2.5;
  controls.enableDamping = !studio;
  controls.autoRotateSpeed = studio ? 1.5 : 1.8;
  controls.update();
  controls.saveState();
  let dirty = true;
  const invalidate = () => {
    dirty = true;
    if (studio) renderer.domElement.setAttribute('aria-busy','true');
  };
  controls.addEventListener('change', invalidate);
  function resize() {
    invalidate();
    // Keep the same resolution during motion. Limit memory on wide displays.
    const ratio = studio ? Math.min(2.5, Math.max(devicePixelRatio, 1536/innerHeight),
      Math.sqrt(6e6/(innerWidth*innerHeight))) : Math.min(devicePixelRatio, 2);
    renderer.setPixelRatio(ratio);
    renderer.setSize(innerWidth,innerHeight);
    view.aspect = innerWidth / innerHeight;
    view.fov = verticalFov(Math.max(halfHeight, halfWidth/view.aspect));
    view.updateProjectionMatrix();
  }
  resize();
  window.addEventListener('resize', resize);
  // Use the training rasterizer's covariance expansion in the full-precision viewer.
  const settings = studio ? {accumExtSplats:true, preBlurAmount:.26,
    blurAmount:.04, sortRadial:false, enableLod:false} : {};
  const spark = new SparkRenderer({renderer, autoUpdate:!studio,
    onDirty:studio ? undefined : invalidate, ...settings});
  scene.add(spark);
  const mesh = __HOSTED__ ? await loadOnline() :
    new SplatMesh({fileBytes:bytes,fileName:'model.ply',extSplats:studio});
  scene.add(mesh);
  await mesh.initialized;
  document.querySelector('output').textContent = count.toLocaleString() + ' 个高斯点';
  const auto = document.getElementById('auto');
  function rotate(flag) {
    controls.autoRotate = flag;
    auto.textContent = flag ? '暂停旋转' : '自动旋转';
  }
  auto.onclick = () => rotate(!controls.autoRotate);
  controls.addEventListener('start', () => rotate(false));
  const reset = document.getElementById('reset');
  reset.onclick = () => {rotate(false);controls.reset()};
  if (studio) {
    const mode = document.getElementById('mode');
    const portrait = document.getElementById('portrait');
    const angle = document.getElementById('angle');
    const floor = document.getElementById('floor');
    const feet = origin.clone().addScaledVector(view.up,-.375*frameHeight);
    let closeUp = false;
    function lock(flag) {
      locked = flag;
      controls.minPolarAngle = flag ? polar : 0;
      controls.maxPolarAngle = flag ? polar : Math.PI;
      mode.textContent = flag ? '自由视角' : '水平环绕';
      controls.update();
      invalidate();
    }
    function focus(direction, detail) {
      rotate(false);
      closeUp = detail;
      portrait.textContent = detail ? '全身' : '面部';
      controls.target.copy(origin).addScaledVector(view.up,detail ? .271*frameHeight : 0);
      view.position.copy(controls.target).addScaledVector(direction, r*(detail ? .306 : 1));
      controls.update();
    }
    mode.onclick = () => lock(!locked);
    portrait.onclick = () => focus(view.position.clone().sub(controls.target).normalize(),!closeUp);
    document.getElementById('back').onclick = () => focus(front.clone().applyAxisAngle(view.up,Math.PI), closeUp);
    reset.onclick = () => {lock(true);focus(front,false)};
    const delta = new THREE.Vector3();
    const foot = new THREE.Vector3();
    function updateLabels() {
      delta.copy(view.position).sub(controls.target);
      const degrees = Math.atan2(delta.dot(side),delta.dot(levelFront))*180/Math.PI;
      angle.textContent = String((Math.round(degrees)+360)%360).padStart(3,'0')+'°';
      view.updateMatrixWorld();
      foot.copy(feet).project(view);
      floor.style.left = (foot.x+1)*50+'%';
      floor.style.top = (1-foot.y)*50+'%';
      floor.style.width = (34*r/delta.length())+'vh';
      floor.hidden = !locked || Math.abs(foot.y)>1;
    }
    window.addEventListener('keydown', e => {
      if (e.altKey || e.ctrlKey || e.metaKey || !['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
      e.preventDefault();
      rotate(false);
      const step = (e.shiftKey ? 15 : 1) * (e.key === 'ArrowRight' ? 1 : -1);
      view.position.sub(controls.target).applyAxisAngle(view.up, step*Math.PI/180).add(controls.target);
      controls.update();
    });
    lock(true);
    controls.addEventListener('change', updateLabels);
    window.addEventListener('resize', updateLabels);
    updateLabels();
  }
  let last = performance.now();
  const frame = view.clone();
  let sorting = false;
  renderer.setAnimationLoop(async now => {
    if (sorting) return;
    controls.update(Math.max(0, Math.min(.05,(now-last)/1000)));
    last = now;
    if (!dirty) return;
    dirty = false;
    if (!studio) {
      renderer.render(scene,view);
      return;
    }
    // Sort and draw using the exact same pose. Pointer events can update the
    // next pose while the worker is still ordering the current frame.
    sorting = true;
    try {
      frame.copy(view);
      if (captureOrbit && locked) {
        // Zoom by cropping the original frustum. Moving the camera close to
        // the face changes parallax and reveals unobserved surfaces.
        const ray = view.position.clone().sub(controls.target);
        const scale = ray.length()/r;
        const offset = controls.target.clone().sub(origin).applyQuaternion(view.quaternion.clone().invert());
        frame.position.copy(origin).addScaledVector(ray.normalize(),r);
        const span = 2*r*Math.tan(view.fov*Math.PI/360);
        frame.setViewOffset(view.aspect, 1, (1-scale)*view.aspect/2 + offset.x/span,
          (1-scale)/2 - offset.y/span, view.aspect*scale, scale);
      }
      frame.updateMatrixWorld();
      scene.updateMatrixWorld();
      await spark.update({scene,camera:frame});
      renderer.render(scene,frame);
      if (__HOSTED__) showScene();
      if (!dirty) renderer.domElement.setAttribute('aria-busy','false');
    } catch (error) {
      renderer.setAnimationLoop(null);
      document.querySelector('output').textContent = '显示失败 · ' + error.message;
      if (__HOSTED__) showFailure();
      console.error(error);
    } finally {
      sorting = false;
    }
  });
}
main().catch(error => {
  if (__HOSTED__) showFailure();
  document.querySelector('output').textContent = '加载失败 · ' + error.message;
  console.error(error);
});
