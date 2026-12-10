import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { AttentionMode, InferenceResult, LoadedSample } from '../types';
import {
  attentionToRgb,
  computeChannelSalience,
  extractTopAttentionArcs,
  getElectrodeDisplayName,
  getLobeTag,
  mniToScene,
} from '../utils/montages';

interface ScalpScene3DProps {
  sample: LoadedSample | null;
  result: InferenceResult | null;
  attentionMode: AttentionMode;
  timePatch: number | null;
  topKArcs: number;
  showHeatmap: boolean;
  showLabels: boolean;
  showDropped: boolean;
  autoOrbit: boolean;
  selectedChannelIdx: number | null;
  onSelectChannel: (idx: number | null) => void;
}

type CameraView = 'iso' | 'top' | 'left' | 'front' | 'rear';

const CAMERA_PRESETS: Record<CameraView, [number, number, number]> = {
  iso: [2.15, 1.35, 2.25],
  top: [0.0, 3.25, 0.08],
  left: [-3.15, 0.45, 0.0],
  front: [0.0, 0.55, 3.15],
  rear: [0.0, 0.55, -3.15],
};

function createScalpGeometry(): THREE.BufferGeometry {
  // Upper-to-lower cranial ellipsoid dome matching PhysioNet MNI305 coordinates
  const geom = new THREE.SphereGeometry(1, 64, 48, 0, Math.PI * 2, 0, Math.PI * 0.68);
  const pos = geom.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i) * 0.855;
    const y = pos.getY(i) * 0.96;
    const z = pos.getZ(i) * 1.025;
    pos.setXYZ(i, x, y, z);
  }
  pos.needsUpdate = true;
  geom.computeVertexNormals();
  const colors = new Float32Array(pos.count * 3);
  geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  return geom;
}

function createCortexGroup(): THREE.Group {
  const group = new THREE.Group();

  // Left and right stylized cortical hemispheres
  for (const side of [-1, 1]) {
    const hemi = new THREE.SphereGeometry(1, 32, 24);
    const pos = hemi.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      let x = pos.getX(i);
      let y = pos.getY(i);
      let z = pos.getZ(i);
      // Flatten medial wall facing longitudinal fissure
      if (side * x < 0) {
        x *= 0.25;
      }
      // Subtle cortical fold modulation (purely anatomical shell geometry)
      const fold = 1.0 + 0.025 * Math.sin(z * 11.0 + y * 5.0) * Math.cos(x * 9.0 - y * 7.0);
      pos.setXYZ(
        i,
        (x * 0.34 + side * 0.24) * fold,
        (y * 0.64 + 0.08) * fold,
        (z * 0.78 - 0.03) * fold,
      );
    }
    hemi.computeVertexNormals();

    const solidMat = new THREE.MeshPhysicalMaterial({
      color: 0x0c1522,
      emissive: 0x071320,
      roughness: 0.72,
      metalness: 0.08,
      transparent: true,
      opacity: 0.82,
    });
    const mesh = new THREE.Mesh(hemi, solidMat);
    group.add(mesh);

    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x1e3a5f,
      wireframe: true,
      transparent: true,
      opacity: 0.14,
    });
    group.add(new THREE.Mesh(hemi, wireMat));
  }

  return group;
}

function createAnatomicalContext(): THREE.Group {
  const group = new THREE.Group();

  // Subtle head silhouette contour below the scalp dome
  const jawGeom = new THREE.SphereGeometry(1, 40, 24, 0, Math.PI * 2, Math.PI * 0.56, Math.PI * 0.36);
  const jawPos = jawGeom.attributes.position;
  for (let i = 0; i < jawPos.count; i++) {
    const x = jawPos.getX(i) * 0.78;
    const y = jawPos.getY(i) * 0.92;
    const z = jawPos.getZ(i) * 0.92;
    jawPos.setXYZ(i, x, y, z);
  }
  jawGeom.computeVertexNormals();
  const jawMat = new THREE.MeshBasicMaterial({
    color: 0x1a2638,
    wireframe: true,
    transparent: true,
    opacity: 0.12,
  });
  group.add(new THREE.Mesh(jawGeom, jawMat));

  // Nose bridge landmark (+Z = Anterior)
  const noseShape = new THREE.ConeGeometry(0.11, 0.26, 4);
  noseShape.rotateX(Math.PI * 0.52);
  noseShape.rotateZ(Math.PI * 0.25);
  const noseMat = new THREE.MeshStandardMaterial({
    color: 0x263449,
    roughness: 0.7,
    metalness: 0.1,
    transparent: true,
    opacity: 0.55,
  });
  const nose = new THREE.Mesh(noseShape, noseMat);
  nose.position.set(0, -0.22, 1.07);
  group.add(nose);

  // Subtle ear rings at preauricular positions (+/-X)
  const earGeom = new THREE.TorusGeometry(0.14, 0.018, 10, 28);
  earGeom.rotateY(Math.PI / 2);
  earGeom.scale(1, 1.35, 0.78);
  const earMat = new THREE.MeshStandardMaterial({
    color: 0x2a3b54,
    roughness: 0.6,
    transparent: true,
    opacity: 0.45,
  });
  for (const side of [-1, 1]) {
    const ear = new THREE.Mesh(earGeom, earMat);
    ear.position.set(side * 0.88, -0.27, -0.04);
    group.add(ear);
  }

  // Subtle MNI equatorial reference ring + cardinal ticks beneath head
  const ringGeom = new THREE.RingGeometry(1.18, 1.192, 96);
  ringGeom.rotateX(-Math.PI / 2);
  const ringMat = new THREE.MeshBasicMaterial({
    color: 0x24344d,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.45,
  });
  const ring = new THREE.Mesh(ringGeom, ringMat);
  ring.position.y = -0.82;
  group.add(ring);

  const innerRingGeom = new THREE.RingGeometry(0.92, 0.928, 72);
  innerRingGeom.rotateX(-Math.PI / 2);
  const innerRing = new THREE.Mesh(innerRingGeom, ringMat.clone());
  innerRing.position.y = -0.82;
  (innerRing.material as THREE.MeshBasicMaterial).opacity = 0.22;
  group.add(innerRing);

  return group;
}

export const ScalpScene3D: React.FC<ScalpScene3DProps> = ({
  sample,
  result,
  attentionMode,
  timePatch,
  topKArcs,
  showHeatmap,
  showLabels,
  showDropped,
  autoOrbit,
  selectedChannelIdx,
  onSelectChannel,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const labelCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const [activeView, setActiveView] = useState<CameraView>('iso');

  // Refs shared with the animation loop without causing WebGL recreation
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const scalpMeshRef = useRef<THREE.Mesh | null>(null);
  const activeGroupRef = useRef<THREE.Group | null>(null);
  const droppedGroupRef = useRef<THREE.Group | null>(null);
  const arcsGroupRef = useRef<THREE.Group | null>(null);
  const haloMeshRef = useRef<THREE.Mesh | null>(null);
  const activeMeshesRef = useRef<THREE.Mesh[]>([]);
  const cameraTargetPosRef = useRef<THREE.Vector3 | null>(null);

  const salience = useMemo(() => {
    if (!result) return null;
    return computeChannelSalience(result, attentionMode, timePatch);
  }, [result, attentionMode, timePatch]);

  const arcs = useMemo(() => {
    if (!result) return [];
    return extractTopAttentionArcs(result, timePatch, topKArcs, selectedChannelIdx);
  }, [result, timePatch, topKArcs, selectedChannelIdx]);

  // Keep latest label projection state in ref for 60fps overlay drawing
  const overlayStateRef = useRef<{
    result: InferenceResult | null;
    normalized: Float32Array | null;
    showLabels: boolean;
    hoveredIdx: number | null;
    selectedChannelIdx: number | null;
    autoOrbit: boolean;
  }>({
    result: null,
    normalized: null,
    showLabels: true,
    hoveredIdx: null,
    selectedChannelIdx: null,
    autoOrbit: true,
  });

  useEffect(() => {
    overlayStateRef.current = {
      result,
      normalized: salience?.normalized ?? null,
      showLabels,
      hoveredIdx,
      selectedChannelIdx,
      autoOrbit,
    };
  }, [result, salience, showLabels, hoveredIdx, selectedChannelIdx, autoOrbit]);

  // Initialize Three.js scene once
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    sceneRef.current = scene;

    const width = container.clientWidth || 800;
    const height = container.clientHeight || 560;
    const camera = new THREE.PerspectiveCamera(38, width / height, 0.1, 40);
    camera.position.set(...CAMERA_PRESETS.iso);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.1;
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.minDistance = 1.85;
    controls.maxDistance = 5.5;
    controls.target.set(0, 0.05, 0);
    controls.autoRotateSpeed = 0.55;
    controlsRef.current = controls;

    // Subtle scientific three-point lighting
    scene.add(new THREE.AmbientLight(0x8aa4c8, 0.85));
    const keyLight = new THREE.DirectionalLight(0xe0f2fe, 1.35);
    keyLight.position.set(3.5, 4.5, 3.2);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.65);
    rimLight.position.set(-3.5, 2.0, -3.5);
    scene.add(rimLight);
    const fillLight = new THREE.DirectionalLight(0xf59e0b, 0.25);
    fillLight.position.set(0.0, -3.0, 2.5);
    scene.add(fillLight);

    // Cortex & anatomical frame
    scene.add(createCortexGroup());
    scene.add(createAnatomicalContext());

    // Scalp heatmap dome
    const scalpGeom = createScalpGeometry();
    const scalpMat = new THREE.MeshPhongMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.72,
      shininess: 28,
      specular: new THREE.Color(0x1e293b),
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const scalpMesh = new THREE.Mesh(scalpGeom, scalpMat);
    scalpMesh.renderOrder = 1;
    scene.add(scalpMesh);
    scalpMeshRef.current = scalpMesh;

    // Dynamic groups
    const droppedGroup = new THREE.Group();
    const activeGroup = new THREE.Group();
    const arcsGroup = new THREE.Group();
    scene.add(droppedGroup);
    scene.add(activeGroup);
    scene.add(arcsGroup);
    droppedGroupRef.current = droppedGroup;
    activeGroupRef.current = activeGroup;
    arcsGroupRef.current = arcsGroup;

    // Selection/hover halo ring
    const haloGeom = new THREE.RingGeometry(0.058, 0.082, 32);
    const haloMat = new THREE.MeshBasicMaterial({
      color: 0xfef08a,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.92,
      depthTest: false,
    });
    const haloMesh = new THREE.Mesh(haloGeom, haloMat);
    haloMesh.visible = false;
    haloMesh.renderOrder = 5;
    scene.add(haloMesh);
    haloMeshRef.current = haloMesh;

    // Raycasting for hover & click inspection
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let pointerDownPos = { x: 0, y: 0 };

    const updatePointer = (ev: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    };

    const onPointerMove = (ev: PointerEvent) => {
      updatePointer(ev);
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(activeMeshesRef.current, false);
      if (hits.length > 0) {
        const idx = hits[0].object.userData.activeIdx as number;
        setHoveredIdx(idx);
        renderer.domElement.style.cursor = 'pointer';
      } else {
        setHoveredIdx(null);
        renderer.domElement.style.cursor = 'grab';
      }
    };

    const onPointerDown = (ev: PointerEvent) => {
      pointerDownPos = { x: ev.clientX, y: ev.clientY };
      cameraTargetPosRef.current = null;
    };

    const onPointerUp = (ev: PointerEvent) => {
      const dx = ev.clientX - pointerDownPos.x;
      const dy = ev.clientY - pointerDownPos.y;
      if (dx * dx + dy * dy > 25) return; // drag, not click
      updatePointer(ev);
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(activeMeshesRef.current, false);
      if (hits.length > 0) {
        const idx = hits[0].object.userData.activeIdx as number;
        onSelectChannel(overlayStateRef.current.selectedChannelIdx === idx ? null : idx);
      } else {
        onSelectChannel(null);
      }
    };

    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointerup', onPointerUp);

    // Resize observer
    const ro = new ResizeObserver(() => {
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w === 0 || h === 0) return;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    ro.observe(container);

    // Render loop + crisp 2D projected labels
    let rafId = 0;
    const projVec = new THREE.Vector3();
    const camDir = new THREE.Vector3();
    const cardinalPoints: { label: string; pos: THREE.Vector3 }[] = [
      { label: 'ANT', pos: new THREE.Vector3(0, -0.8, 1.32) },
      { label: 'POST', pos: new THREE.Vector3(0, -0.8, -1.32) },
      { label: 'L', pos: new THREE.Vector3(-1.32, -0.8, 0) },
      { label: 'R', pos: new THREE.Vector3(1.32, -0.8, 0) },
    ];

    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const st = overlayStateRef.current;

      controls.autoRotate = st.autoOrbit && st.hoveredIdx === null;
      if (cameraTargetPosRef.current) {
        camera.position.lerp(cameraTargetPosRef.current, 0.12);
        if (camera.position.distanceTo(cameraTargetPosRef.current) < 0.02) {
          cameraTargetPosRef.current = null;
        }
      }
      controls.update();

      // Orient halo ring toward camera
      const focusIdx = st.hoveredIdx ?? st.selectedChannelIdx;
      if (haloMeshRef.current && st.result && focusIdx !== null && focusIdx < st.result.activePositions.length) {
        const p = mniToScene(st.result.activePositions[focusIdx]);
        haloMeshRef.current.position.set(p[0] * 1.02, p[1] * 1.02, p[2] * 1.02);
        haloMeshRef.current.quaternion.copy(camera.quaternion);
        haloMeshRef.current.visible = true;
      } else if (haloMeshRef.current) {
        haloMeshRef.current.visible = false;
      }

      renderer.render(scene, camera);

      // Draw crisp 2D electrode & orientation labels on aligned canvas
      const labelCanvas = labelCanvasRef.current;
      if (labelCanvas) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = container.clientWidth;
        const h = container.clientHeight;
        if (labelCanvas.width !== Math.round(w * dpr) || labelCanvas.height !== Math.round(h * dpr)) {
          labelCanvas.width = Math.round(w * dpr);
          labelCanvas.height = Math.round(h * dpr);
        }
        const ctx = labelCanvas.getContext('2d');
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, w, h);

          // Cardinal MNI orientation tags
          ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          for (const cp of cardinalPoints) {
            projVec.copy(cp.pos).project(camera);
            if (projVec.z < 1) {
              const sx = (projVec.x * 0.5 + 0.5) * w;
              const sy = (-projVec.y * 0.5 + 0.5) * h;
              ctx.fillStyle = 'rgba(148, 163, 184, 0.52)';
              ctx.fillText(cp.label, sx, sy);
            }
          }

          if (st.result && st.normalized) {
            camera.getWorldDirection(camDir);
            const c = st.result.activeChannels.length;
            const showAll = st.showLabels && c <= 19;
            // For 64ch cap, show labels for top 14 electrodes + hovered/selected so it stays crisp
            const labelMask = new Uint8Array(c);
            if (st.showLabels) {
              if (showAll) {
                labelMask.fill(1);
              } else {
                const ranked = Array.from({ length: c }, (_, i) => i).sort(
                  (a, b) => st.normalized![b] - st.normalized![a],
                );
                for (let k = 0; k < Math.min(14, c); k++) {
                  labelMask[ranked[k]] = 1;
                }
              }
            }
            if (st.hoveredIdx !== null && st.hoveredIdx < c) labelMask[st.hoveredIdx] = 1;
            if (st.selectedChannelIdx !== null && st.selectedChannelIdx < c) labelMask[st.selectedChannelIdx] = 1;

            for (let i = 0; i < c; i++) {
              if (!labelMask[i]) continue;
              const p = mniToScene(st.result.activePositions[i]);
              projVec.set(p[0] * 1.07, p[1] * 1.07 + 0.04, p[2] * 1.07);
              // Depth fade based on whether electrode faces camera
              const dot =
                p[0] * (camera.position.x - p[0]) +
                p[1] * (camera.position.y - p[1]) +
                p[2] * (camera.position.z - p[2]);
              const frontFacing = dot > -0.15;
              const isFocus = i === st.hoveredIdx || i === st.selectedChannelIdx;
              if (!frontFacing && !isFocus) continue;

              projVec.project(camera);
              if (projVec.z >= 1) continue;
              const sx = (projVec.x * 0.5 + 0.5) * w;
              const sy = (-projVec.y * 0.5 + 0.5) * h;

              const text = getElectrodeDisplayName(st.result.activeChannels[i], st.result.montageId);
              const att = st.normalized[i];
              ctx.font = isFocus
                ? '700 11px ui-monospace, SFMono-Regular, Menlo, monospace'
                : '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
              const tw = ctx.measureText(text).width;
              ctx.fillStyle = isFocus ? 'rgba(15, 23, 42, 0.92)' : 'rgba(9, 11, 16, 0.72)';
              ctx.fillRect(sx - tw / 2 - 4, sy - 8, tw + 8, 15);
              ctx.strokeStyle = isFocus
                ? 'rgba(250, 204, 21, 0.9)'
                : att > 0.72
                  ? 'rgba(245, 158, 11, 0.55)'
                  : 'rgba(56, 189, 248, 0.35)';
              ctx.lineWidth = 1;
              ctx.strokeRect(sx - tw / 2 - 4, sy - 8, tw + 8, 15);
              ctx.fillStyle = isFocus ? '#fef08a' : att > 0.72 ? '#fde68a' : '#e2e8f0';
              ctx.fillText(text, sx, sy);
            }
          }
        }
      }
    };

    animate();

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [onSelectChannel]);

  // Update Scalp Heatmap Vertex Colors whenever inference / timePatch / attentionMode / showHeatmap changes
  useEffect(() => {
    const scalpMesh = scalpMeshRef.current;
    if (!scalpMesh) return;
    scalpMesh.visible = showHeatmap;
    if (!result || !salience || !showHeatmap) return;

    const geom = scalpMesh.geometry;
    const pos = geom.attributes.position;
    const col = geom.attributes.color;
    const c = result.activePositions.length;

    const elecCoords = result.activePositions.map((p) => mniToScene(p));
    // Adaptive spatial kernel radius so both dense 64ch and sparse 4ch render crisp topographies
    const sigma = c >= 40 ? 0.34 : c >= 14 ? 0.48 : 0.64;
    const invTwoSigma2 = 1.0 / (2.0 * sigma * sigma);
    const falloffSigma = c >= 40 ? 0.75 : c >= 14 ? 0.85 : 0.72;
    const invFalloff2 = 1.0 / (2.0 * falloffSigma * falloffSigma);

    for (let v = 0; v < pos.count; v++) {
      const vx = pos.getX(v);
      const vy = pos.getY(v);
      const vz = pos.getZ(v);

      let wSum = 0;
      let valSum = 0;
      let minDist2 = Infinity;

      for (let i = 0; i < c; i++) {
        const dx = vx - elecCoords[i][0];
        const dy = vy - elecCoords[i][1];
        const dz = vz - elecCoords[i][2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < minDist2) minDist2 = d2;
        const w = Math.exp(-d2 * invTwoSigma2);
        wSum += w;
        valSum += w * salience.normalized[i];
      }

      const interp = wSum > 1e-8 ? valSum / wSum : 0;
      // Attenuate heatmap softly in uncovered scalp zones (especially vivid on 4ch Muse!)
      const coverage = Math.exp(-minDist2 * invFalloff2);
      const intensity = interp * (0.18 + 0.82 * coverage);
      const [r, g, b] = attentionToRgb(intensity);
      col.setXYZ(v, r, g, b);
    }
    col.needsUpdate = true;
  }, [result, salience, showHeatmap]);

  // Update Active & Dropped Electrode Spheres
  useEffect(() => {
    const activeGroup = activeGroupRef.current;
    const droppedGroup = droppedGroupRef.current;
    if (!activeGroup || !droppedGroup) return;

    // Dispose old meshes
    const clearGroup = (g: THREE.Group) => {
      while (g.children.length > 0) {
        const child = g.children.pop() as THREE.Mesh;
        child.geometry.dispose();
        if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
        else child.material.dispose();
      }
    };
    clearGroup(activeGroup);
    clearGroup(droppedGroup);
    activeMeshesRef.current = [];

    if (!sample || !result || !salience) return;

    const activeSet = new Set(result.activeIndices);
    const sphereGeom = new THREE.SphereGeometry(1, 18, 14);

    // Dropped clinical sites (ghostly markers showing exact spatial dropout)
    if (showDropped) {
      const droppedMat = new THREE.MeshBasicMaterial({
        color: 0x475569,
        transparent: true,
        opacity: 0.3,
      });
      for (let i = 0; i < sample.positionsMni.length; i++) {
        if (activeSet.has(i)) continue;
        const p = mniToScene(sample.positionsMni[i]);
        const mesh = new THREE.Mesh(sphereGeom.clone(), droppedMat.clone());
        mesh.position.set(p[0] * 1.015, p[1] * 1.015, p[2] * 1.015);
        mesh.scale.setScalar(0.016);
        droppedGroup.add(mesh);
      }
    }

    // Active electrodes sized & colored by real ONNX attention weight
    const baseRadius = result.activeChannels.length <= 19 ? 0.032 : 0.024;
    for (let i = 0; i < result.activePositions.length; i++) {
      const p = mniToScene(result.activePositions[i]);
      const norm = salience.normalized[i];
      const [r, g, b] = attentionToRgb(0.22 + 0.78 * norm);
      const color = new THREE.Color(r, g, b);
      const mat = new THREE.MeshStandardMaterial({
        color,
        emissive: color,
        emissiveIntensity: 0.35 + norm * 0.95,
        roughness: 0.25,
        metalness: 0.15,
      });
      const mesh = new THREE.Mesh(sphereGeom.clone(), mat);
      mesh.position.set(p[0] * 1.018, p[1] * 1.018, p[2] * 1.018);
      const radius = baseRadius * (0.82 + 0.72 * norm);
      mesh.scale.setScalar(radius);
      mesh.userData = { activeIdx: i };
      mesh.renderOrder = 3;
      activeGroup.add(mesh);
      activeMeshesRef.current.push(mesh);
    }
    sphereGeom.dispose();
  }, [sample, result, salience, showDropped]);

  // Update Glowing Top-K Cross-Electrode Attention Arcs
  useEffect(() => {
    const arcsGroup = arcsGroupRef.current;
    if (!arcsGroup) return;

    while (arcsGroup.children.length > 0) {
      const child = arcsGroup.children.pop() as THREE.Mesh;
      child.geometry.dispose();
      if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
      else child.material.dispose();
    }

    if (!result || arcs.length === 0) return;

    for (const arc of arcs) {
      const a = mniToScene(result.activePositions[arc.fromIdx]);
      const b = mniToScene(result.activePositions[arc.toIdx]);
      const start = new THREE.Vector3(a[0] * 1.02, a[1] * 1.02, a[2] * 1.02);
      const end = new THREE.Vector3(b[0] * 1.02, b[1] * 1.02, b[2] * 1.02);
      const dist = start.distanceTo(end);
      const mid = start.clone().add(end).multiplyScalar(0.5);
      // Lift midpoint radially outside the scalp proportional to chord distance
      const midLen = mid.length();
      if (midLen > 0.001) {
        mid.normalize().multiplyScalar(Math.max(1.06, midLen) + 0.12 + dist * 0.22);
      } else {
        mid.set(0, 1.35, 0);
      }

      const curve = new THREE.QuadraticBezierCurve3(start, mid, end);
      const radius = 0.0038 + arc.normalized * 0.0055;
      const tubeGeom = new THREE.TubeGeometry(curve, 28, radius, 6, false);
      const [r, g, bCol] = attentionToRgb(0.45 + 0.55 * arc.normalized);
      const tubeMat = new THREE.MeshBasicMaterial({
        color: new THREE.Color(r, g, bCol),
        transparent: true,
        opacity: 0.28 + arc.normalized * 0.62,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(tubeGeom, tubeMat);
      mesh.renderOrder = 4;
      arcsGroup.add(mesh);
    }
  }, [result, arcs]);

  const handleSetView = (view: CameraView) => {
    setActiveView(view);
    cameraTargetPosRef.current = new THREE.Vector3(...CAMERA_PRESETS[view]);
  };

  // Inspected electrode readout (hovered takes priority over clicked)
  const inspectedIdx = hoveredIdx ?? selectedChannelIdx;
  const inspectedInfo = useMemo(() => {
    if (inspectedIdx === null || !result || !salience || inspectedIdx >= result.activeChannels.length) {
      return null;
    }
    const name = result.activeChannels[inspectedIdx];
    const pos = result.activePositions[inspectedIdx];
    const val = salience.rawValues[inspectedIdx];
    const norm = salience.normalized[inspectedIdx];
    // Rank among active electrodes
    let rank = 1;
    for (let i = 0; i < salience.rawValues.length; i++) {
      if (salience.rawValues[i] > val) rank++;
    }
    return {
      displayName: getElectrodeDisplayName(name, result.montageId),
      lobe: getLobeTag(name),
      mniMm: [Math.round(pos[0] * 1000), Math.round(pos[1] * 1000), Math.round(pos[2] * 1000)],
      rawAttn: val,
      norm,
      rank,
      total: result.activeChannels.length,
    };
  }, [inspectedIdx, result, salience]);

  return (
    <div className="viewport-wrapper">
      <div ref={containerRef} className="three-canvas-host" />
      <canvas ref={labelCanvasRef} className="label-overlay-canvas" />

      {/* Camera preset bar */}
      <div className="camera-toolbar">
        {(['iso', 'top', 'left', 'front', 'rear'] as CameraView[]).map((v) => (
          <button
            key={v}
            type="button"
            className={`cam-btn ${activeView === v ? 'active' : ''}`}
            onClick={() => handleSetView(v)}
          >
            {v.toUpperCase()}
          </button>
        ))}
      </div>

      {/* Colorbar legend */}
      <div className="colorbar-overlay">
        <div className="colorbar-labels mono">
          <span>LOW</span>
          <span>ATTENTION</span>
          <span>PEAK</span>
        </div>
        <div className="colorbar-gradient" />
      </div>

      {/* Inspected electrode floating HUD */}
      {inspectedInfo && (
        <div className="electrode-hud">
          <div className="electrode-hud-top">
            <span className="electrode-name mono">{inspectedInfo.displayName}</span>
            <span className="electrode-lobe">{inspectedInfo.lobe}</span>
            <span className="electrode-rank mono">
              #{inspectedInfo.rank}/{inspectedInfo.total}
            </span>
          </div>
          <div className="electrode-hud-meta mono">
            <span>
              MNI305 ({inspectedInfo.mniMm[0]}, {inspectedInfo.mniMm[1]}, {inspectedInfo.mniMm[2]}) mm
            </span>
            <span>attn {(inspectedInfo.rawAttn * 1000).toFixed(3)}e-3</span>
          </div>
        </div>
      )}

      {/* Time window pill inside canvas */}
      <div className="window-pill mono">
        {timePatch === null
          ? 'WINDOW: FULL 8.0s AVG (16 PATCHES)'
          : `PATCH ${String(timePatch + 1).padStart(2, '0')}/16  ·  ${(timePatch * 0.5).toFixed(1)}s - ${((timePatch + 1) * 0.5).toFixed(1)}s`}
      </div>
    </div>
  );
};
