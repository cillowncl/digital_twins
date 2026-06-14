// =============================================================================
// twin3d.js  —  Digital Twin frontend
// =============================================================================
//
// COORDINATE CONVENTION (matches app_live_3d.py):
//
//   server odom_yaw = rollator-forward yaw in Three.js world space
//     - yaw=0   → rollator faces Three.js -Z (into screen from default camera)
//     - yaw=π/2 → rollator faces Three.js +X (right)
//
//   Frontend:
//     rollHeading = odom_yaw            (NO +Math.PI offset here)
//     rollatorGroup.rotation.y = rollHeading
//     skeletonGroup.rotation.y = Math.PI  (local, flips skeleton to face forward)
//
//   Obstacle angles (D415 is forward-facing, same frame as rollator):
//     OBS_A = { left: +Math.PI/4, center: 0, right: -Math.PI/4 }
//     rollator left  = +angle from forward heading
//     rollator right = -angle from forward heading
//
//   Depth arc (D415 forward-facing):
//     Three.js forward = -Z, so cos/sin mapping must negate heading.
//     ang = -rollHeading + (-fov/2 + (i/(n-1))*fov)
//     World position:
//       px = rollX + sin(ang) * d   — but sin(-rollHeading) = -sin(rollHeading)
//       pz = rollZ - cos(ang) * d   — -cos(-rollHeading)   = -cos(rollHeading)
//     Expanded:
//       ang = -rollHeading + (fov/2 - (i/(n-1))*fov)
//       px  = rollX + Math.sin(ang) * d
//       pz  = rollZ - Math.cos(ang) * d
//     This correctly fans in FRONT of the rollator in Three.js world space.
//
// INITIAL POSITION (matches app_live_3d.py):
//   INITIAL_X = -2.7   INITIAL_Z = -0.7   (left bottom corner, facing -Z)
//
// =============================================================================

const CONFIG = {
  rollator: {
    glb:          '/static/models/rollator.glb',
    targetHeight: 0.90,
    wheelRadius:  0.07,
  },

  env: {
    candidates: [
      '/static/models/CMS%20mesh.obj',
      '/static/models/CMS mesh.obj',
    ],
    targetSize:  10,
    opacity:     0.75,
    rotationY:   0,
    offsetX:     0,
    offsetZ:     0,
  },

  skeleton: {
    scale:         1,
    yShift:        1.0,
    zCompress:     1,
    zShift:        0.3,
    personOffsetZ: 0.05,
  },

  odometry: {
    alphaPos:  0.5,
    roomBound: 9.0,
    px_per_m:  55,
  },

  depth: {
    fovDeg:    70,
    maxRange:  5.0,
    pointSize: 0.045,
    camHeight: 0.5,
  },

  coins: {
    // Three coins along the rollator's rightward path from initial position.
    // Initial position: x=-2.7, z=-0.7  →  coins spaced 2m apart in +X direction.
    positions: [
      // [-2, -0.7],   // coin 1: at starting position
      // [-1, -0.7],   // coin 2: 2m to the right
      // [ 0, -1],   // coin 3: 4m to the rightc
      // [ 0.5, -1.5],
      [-2.5, -1],
      [-2.5, -1.2],
      [-2.5, -1.5],
    ],
    pickupRadius: 0.45,
    height:       0.10,
  },
};

// =============================================================================
// SECTION 2 — WebGL detection & renderer init
// =============================================================================
const _tc = document.createElement('canvas');
const _hasWebGL = !!(
  _tc.getContext('webgl2') || _tc.getContext('webgl') || _tc.getContext('experimental-webgl')
);
console.log('[twin] WebGL:', _hasWebGL);

const canvas = document.getElementById('three-canvas');
const wrap   = document.getElementById('canvas-wrap');

// ── World state ───────────────────────────────────────────────────────────────
let rollX = 0, rollZ = 0, rollHeading = 0;
let _tgtX = 0, _tgtZ = 0;
let _startupMs = Date.now();
let _frameN    = 0, _bannerTimer = null;
let latestMetrics = null, latestObs = null;
const layers = { skeleton:true, rollator:true, env:true, depth:true, coins:true };

let scene, camera, renderer, controls;
let skeletonGroup, rollatorGroup, envGroup, coinGroup;
let headMesh, leanLine;
const jointMeshes={}, boneMeshes={}, jointPos={};
const coinMeshes=[], depthPoints=[];
let totalCoins=0, coinsLeft=0, score=0;
let ctx2d=null;

// =============================================================================
// 2-A  WebGL path
// =============================================================================
if (_hasWebGL) {

  renderer = new THREE.WebGLRenderer({ canvas, antialias:true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type    = THREE.PCFSoftShadowMap;
  renderer.setClearColor(0x0d1117, 1);

  scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x0d1117, 0.04);

  camera = new THREE.PerspectiveCamera(55, 1, 0.01, 100);
  camera.position.set(0, 4, 8);
  camera.lookAt(0, 1, 0);

  controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 1, 0);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance   = 0.5;
  controls.maxDistance   = 25;
  controls.maxPolarAngle = Math.PI * 0.85;
  controls.update();

  // Lights
  scene.add(new THREE.AmbientLight(0x8899bb, 0.9));
  const dir = new THREE.DirectionalLight(0xffffff, 1.1);
  dir.position.set(5, 10, 5);
  dir.castShadow = true;
  dir.shadow.mapSize.set(1024, 1024);
  Object.assign(dir.shadow.camera, {near:0.1,far:30,left:-10,right:10,top:10,bottom:-10});
  scene.add(dir);
  const pt = new THREE.PointLight(0x5566ff, 0.4, 16);
  pt.position.set(-4, 4, -3);
  scene.add(pt);

  // Ground
  const gnd = new THREE.Mesh(
    new THREE.PlaneGeometry(30, 30),
    new THREE.MeshStandardMaterial({color:0x161b22, roughness:0.9, metalness:0.1})
  );
  gnd.rotation.x = -Math.PI / 2;
  gnd.receiveShadow = true;
  scene.add(gnd);
  scene.add(new THREE.GridHelper(30, 60, 0x30363d, 0x1e242b));

  rollatorGroup = new THREE.Group();
  scene.add(rollatorGroup);

  skeletonGroup = new THREE.Group();
  skeletonGroup.position.set(0, 0, CONFIG.skeleton.personOffsetZ);
  skeletonGroup.rotation.y = Math.PI;
  rollatorGroup.add(skeletonGroup);

  envGroup  = new THREE.Group(); scene.add(envGroup);
  coinGroup = new THREE.Group(); scene.add(coinGroup);

  const depthGroup = new THREE.Group();
  scene.add(depthGroup);

  // ── Skeleton joints ───────────────────────────────────────────────────────
  const JOINT_NAMES = [
    'left_shoulder','right_shoulder','left_elbow','right_elbow',
    'left_wrist','right_wrist','left_hip','right_hip',
  ];
  const UPPER_PAIRS = [
    ['left_shoulder','right_shoulder'],
    ['left_shoulder','left_elbow'],  ['right_shoulder','right_elbow'],
    ['left_elbow','left_wrist'],     ['right_elbow','right_wrist'],
    ['left_shoulder','left_hip'],    ['right_shoulder','right_hip'],
    ['left_hip','right_hip'],
  ];
  const LOWER_PAIRS = [
    ['left_hip','left_knee'],   ['right_hip','right_knee'],
    ['left_knee','left_ankle'], ['right_knee','right_ankle'],
  ];

  const jMat = new THREE.MeshStandardMaterial({color:0x58a6ff,roughness:0.3,metalness:0.5,emissive:0x112244});
  const bMat = new THREE.MeshStandardMaterial({color:0x8899cc,roughness:0.5,metalness:0.2});
  const lMat = new THREE.MeshStandardMaterial({color:0x446688,roughness:0.6,metalness:0.1,transparent:true,opacity:0.7});

  [...JOINT_NAMES,'left_knee','right_knee','left_ankle','right_ankle'].forEach(n => {
    const low = n.includes('knee') || n.includes('ankle');
    const m = new THREE.Mesh(new THREE.SphereGeometry(0.04,10,10),(low?lMat:jMat).clone());
    m.castShadow = true;
    skeletonGroup.add(m);
    jointMeshes[n] = m;
  });

  headMesh = new THREE.Mesh(new THREE.SphereGeometry(0.1,16,16), jMat.clone());
  headMesh.castShadow = true;
  skeletonGroup.add(headMesh);

  leanLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0,1,0)]),
    new THREE.LineBasicMaterial({color:0xffd700})
  );
  skeletonGroup.add(leanLine);
  leanLine.visible = false;

  function makeBone(key, mat) {
    const m = new THREE.Mesh(new THREE.CylinderGeometry(0.015,0.015,1,8), mat.clone());
    skeletonGroup.add(m);
    boneMeshes[key] = m;
  }
  UPPER_PAIRS.forEach(([a,b]) => makeBone(`${a}__${b}`, bMat));
  LOWER_PAIRS.forEach(([a,b]) => makeBone(`${a}__${b}`, lMat));

  window._UPPER_PAIRS = UPPER_PAIRS;
  window._LOWER_PAIRS = LOWER_PAIRS;
  window._JOINT_NAMES = JOINT_NAMES;

  // ── Load rollator GLB ─────────────────────────────────────────────────────
  (function loadGLB() {
    if (typeof THREE.GLTFLoader !== 'function') {
      console.warn('[twin] GLTFLoader missing, using procedural rollator.');
      _buildProceduralRollator();
      return;
    }
    new THREE.GLTFLoader().load(
      CONFIG.rollator.glb,
      gltf => {
        const model = gltf.scene;
        model.traverse(c => {
          if (c.isMesh) { c.castShadow = true; c.receiveShadow = true; }
        });
        rollatorGroup.add(model);
        _fitRollator(model);
        console.log('[twin] GLB loaded:', CONFIG.rollator.glb);
      },
      xhr => { if (xhr.total) console.log(`[twin] GLB ${(xhr.loaded/xhr.total*100)|0}%`); },
      err => {
        console.warn('[twin] GLB load failed, using procedural rollator:', err.message || err);
        _buildProceduralRollator();
      }
    );
  })();

  function _fitRollator(model) {
    const b0 = new THREE.Box3().setFromObject(model);
    const s0  = new THREE.Vector3(); b0.getSize(s0);
    if (s0.z > s0.y * 1.5) {
      model.rotation.x = -Math.PI / 2;
      console.log('[twin] Rollator: Z-up export detected, corrected');
    }
    const b1 = new THREE.Box3().setFromObject(model);
    const s1  = new THREE.Vector3(); b1.getSize(s1);
    const longest = Math.max(s1.x, s1.y, s1.z);
    if (longest > 0.001) model.scale.setScalar(CONFIG.rollator.targetHeight / longest);
    const b2 = new THREE.Box3().setFromObject(model);
    model.position.y = -b2.min.y + CONFIG.rollator.wheelRadius;
    console.log(`[twin] Rollator fitted: scale=${model.scale.x.toFixed(3)}`);
  }

  function _buildProceduralRollator() {
    const fm = new THREE.MeshStandardMaterial({color:0x7788aa,roughness:0.4,metalness:0.7});
    const wm = new THREE.MeshStandardMaterial({color:0x222233,roughness:0.9,metalness:0.2});
    const gm = new THREE.MeshStandardMaterial({color:0x334455,roughness:0.5,metalness:0.4});
    function add(geo,mat,x,y,z,rx,ry,rz){
      const m=new THREE.Mesh(geo,mat.clone()); m.position.set(x,y,z);
      if(rx)m.rotation.x=rx; if(ry)m.rotation.y=ry; if(rz)m.rotation.z=rz;
      m.castShadow=true; rollatorGroup.add(m);
    }
    add(new THREE.CylinderGeometry(0.014,0.014,0.55,8),fm,-0.20,0.35, 0.13);
    add(new THREE.CylinderGeometry(0.014,0.014,0.55,8),fm, 0.20,0.35, 0.13);
    add(new THREE.CylinderGeometry(0.016,0.016,0.44,8),fm,0,0.62,0.13,0,0,Math.PI/2);
    add(new THREE.CylinderGeometry(0.020,0.020,0.12,12),gm,-0.20,0.63,0.13,0,0,Math.PI/2);
    add(new THREE.CylinderGeometry(0.020,0.020,0.12,12),gm, 0.20,0.63,0.13,0,0,Math.PI/2);
    add(new THREE.BoxGeometry(0.42,0.025,0.32),fm,0,0.30,0.02);
    add(new THREE.CylinderGeometry(0.012,0.012,0.44,8),fm,0,0.10, 0.22,0,0,Math.PI/2);
    add(new THREE.CylinderGeometry(0.012,0.012,0.44,8),fm,0,0.10,-0.16,0,0,Math.PI/2);
    [[-0.20,0.07,0.22],[0.20,0.07,0.22],[-0.20,0.07,-0.18],[0.20,0.07,-0.18]].forEach(([x,y,z])=>{
      add(new THREE.CylinderGeometry(0.07,0.07,0.04,20),wm,x,y,z,Math.PI/2,0,0);
    });
    console.log('[twin] Procedural rollator built');
  }

  // ── Environment OBJ ───────────────────────────────────────────────────────
  (function tryLoadEnv(cands, i) {
    if (i >= cands.length) { console.log('[twin] No environment OBJ found'); return; }
    new THREE.OBJLoader().load(cands[i], obj => {
      obj.traverse(c => {
        if (c.isMesh) {
          c.material = new THREE.MeshStandardMaterial({
            color:0x1e2a3a,roughness:0.9,metalness:0.05,
            transparent:true,opacity:CONFIG.env.opacity
          });
          c.receiveShadow = true;
        }
      });
      const b = new THREE.Box3().setFromObject(obj);
      const s = new THREE.Vector3(); b.getSize(s);
      const md = Math.max(s.x, s.z);
      if (md > 0) obj.scale.setScalar(CONFIG.env.targetSize / md);
      const b2 = new THREE.Box3().setFromObject(obj);
      obj.position.y = -b2.min.y;
      obj.rotation.y = CONFIG.env.rotationY;
      obj.position.x += CONFIG.env.offsetX;
      obj.position.z += CONFIG.env.offsetZ;
      envGroup.add(obj);
      console.log(`[twin] Env loaded: ${cands[i]}`);
    }, undefined, () => tryLoadEnv(cands, i+1));
  })(CONFIG.env.candidates, 0);

  // ── Depth arc points (60 spheres, reused) ─────────────────────────────────
  for (let i=0; i<60; i++) {
    const m = new THREE.Mesh(
      new THREE.SphereGeometry(CONFIG.depth.pointSize, 6, 6),
      new THREE.MeshStandardMaterial({roughness:0.5,metalness:0.3,transparent:true,opacity:0.8})
    );
    m.visible = false;
    depthGroup.add(m);
    depthPoints.push(m);
  }

  // ── Coins ─────────────────────────────────────────────────────────────────
  function spawnCoin(x, z) {
    const c = new THREE.Mesh(
      new THREE.CylinderGeometry(0.12,0.12,0.04,24),
      new THREE.MeshStandardMaterial({color:0xffd700,roughness:0.2,metalness:0.9,emissive:0x332200})
    );
    c.position.set(x, CONFIG.coins.height, z);
    c.castShadow   = true;
    c.userData     = {active:true, originX:x, originZ:z};
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(0.16,0.02,8,24),
      new THREE.MeshStandardMaterial({color:0xffaa00,roughness:0.3,metalness:0.8,emissive:0x221100})
    );
    ring.rotation.x = Math.PI/2;
    c.add(ring);
    coinGroup.add(c);
    coinMeshes.push(c);
    totalCoins++; coinsLeft++;
  }
  CONFIG.coins.positions.forEach(([x,z]) => spawnCoin(x,z));

  new ResizeObserver(() => {
    const w=wrap.clientWidth, h=wrap.clientHeight;
    renderer.setSize(w,h,false);
    camera.aspect = w/h;
    camera.updateProjectionMatrix();
  }).observe(wrap);

} // end WebGL block

// =============================================================================
// 2-B  2D fallback
// =============================================================================
if (!_hasWebGL) {
  ctx2d = canvas.getContext('2d');
  const rsz = () => { canvas.width=wrap.clientWidth; canvas.height=wrap.clientHeight; };
  rsz(); new ResizeObserver(rsz).observe(wrap);

  function stub() {
    const p = {_x:0,_y:0,_z:0,
      set(x,y,z){this._x=x;this._y=y;this._z=z;},
      get x(){return this._x;}, get y(){return this._y;}, get z(){return this._z;}};
    return {position:p, rotation:{y:0}, visible:true, add:()=>{}};
  }
  rollatorGroup=stub(); skeletonGroup=stub(); envGroup=stub(); coinGroup=stub();
  CONFIG.coins.positions.forEach(([x,z]) => {
    coinMeshes.push({position:{x,y:CONFIG.coins.height,z}, userData:{active:true,originX:x,originZ:z}});
    totalCoins++; coinsLeft++;
  });
}

// =============================================================================
// SECTION 3 — Position update
// =============================================================================
window.debugOdom = function() {
  if (!latestMetrics) { console.log('No data yet'); return; }
  console.table({
    'world X (m)':   rollX.toFixed(3),
    'world Z (m)':   rollZ.toFixed(3),
    'heading (°)':   (rollHeading*180/Math.PI).toFixed(1),
    'target X':      _tgtX.toFixed(3),
    'target Z':      _tgtZ.toFixed(3),
    'odom source':   latestMetrics.odom_src || '—',
    'speed (m/s)':   latestMetrics.odom_speed || 0,
    'raw yaw (rad)': (latestMetrics.odom_yaw || 0).toFixed(4),
  });
};

function applyOdom(m) {
  if (m.odom_x === undefined) return;

  _tgtX = m.odom_x;
  _tgtZ = m.odom_z;
  rollHeading = (m.odom_yaw || 0);

  const alpha = CONFIG.odometry.alphaPos;
  rollX += (_tgtX - rollX) * alpha;
  rollZ += (_tgtZ - rollZ) * alpha;

  rollatorGroup.position.set(rollX, 0, rollZ);
  rollatorGroup.rotation.y = rollHeading;

  if (!_hasWebGL) {
    skeletonGroup.position.set(
      rollX + Math.sin(rollHeading + Math.PI) * CONFIG.skeleton.personOffsetZ,
      0,
      rollZ - Math.cos(rollHeading + Math.PI) * CONFIG.skeleton.personOffsetZ
    );
    skeletonGroup.rotation.y = rollHeading + Math.PI;
  }
}

// =============================================================================
// SECTION 4 — Depth arc (D415, forward-facing)
// =============================================================================
const _cNear = new THREE.Color(0xf85149);
const _cFar  = new THREE.Color(0x1e8fff);

function updateDepthArc(scan) {
  if (!_hasWebGL || !scan?.length) return;
  const n   = scan.length;
  const fov = (CONFIG.depth.fovDeg * Math.PI) / 180;

  depthPoints.forEach((pt, i) => {
    if (i >= n || !layers.depth) { pt.visible = false; return; }
    const d = scan[i];
    if (d < 0.1 || d > CONFIG.depth.maxRange) { pt.visible = false; return; }

    const ang = -rollHeading + (fov / 2 - (i / (n - 1)) * fov);

    pt.position.set(
      rollX + Math.sin(ang) * d,
      CONFIG.depth.camHeight,
      rollZ - Math.cos(ang) * d
    );

    const t = Math.max(0, Math.min(1, 1 - d / CONFIG.depth.maxRange));
    pt.material.color.lerpColors(_cFar, _cNear, t);
    pt.material.emissive.copy(pt.material.color).multiplyScalar(0.2);
    pt.material.opacity = 0.55 + t * 0.4;
    pt.visible = true;
  });
}

// =============================================================================
// SECTION 5 — Skeleton update
// =============================================================================
function updateSkeleton(joints, leanAngle) {
  if (!_hasWebGL || !joints) return;
  const C=CONFIG.skeleton, JN=window._JOINT_NAMES||[];

  JN.forEach(name => {
    const v = joints[name];
    if (!v) { delete jointPos[name]; return; }
    jointPos[name] = new THREE.Vector3(
      v[0]*C.scale,
      -v[1]*C.scale + C.yShift,
      -v[2]*C.zCompress + C.zShift
    );
    if (jointMeshes[name]) {
      jointMeshes[name].position.copy(jointPos[name]);
      jointMeshes[name].visible = layers.skeleton;
    }
  });

  const ls=jointPos['left_shoulder'], rs=jointPos['right_shoulder'];
  if (ls&&rs) {
    const midSh = new THREE.Vector3().addVectors(ls,rs).multiplyScalar(0.5);
    headMesh.position.set(midSh.x, midSh.y+0.22, midSh.z);
    headMesh.visible = layers.skeleton;
    const lh=jointPos['left_hip'], rh=jointPos['right_hip'];
    if (lh&&rh&&leanAngle>8) {
      const midHip = new THREE.Vector3().addVectors(lh,rh).multiplyScalar(0.5);
      leanLine.geometry.setFromPoints([midHip, midSh]);
      leanLine.visible = layers.skeleton;
    } else leanLine.visible = false;
  }

  const lhip=jointPos['left_hip'], rhip=jointPos['right_hip'];
  if (lhip&&rhip) {
    const t=Date.now()*0.001, sw=Math.sin(t*1.2)*0.12;
    const legLen=0.34, shin=0.30, gnd=0.06;
    const lKY=Math.max(lhip.y-legLen, gnd+shin);
    const rKY=Math.max(rhip.y-legLen, gnd+shin);
    const lAY=Math.max(lhip.y-legLen-shin, gnd);
    const rAY=Math.max(rhip.y-legLen-shin, gnd);
    jointPos['left_knee']  =new THREE.Vector3(lhip.x-0.05, lKY,  lhip.z+sw);
    jointPos['right_knee'] =new THREE.Vector3(rhip.x+0.05, rKY,  rhip.z-sw);
    jointPos['left_ankle'] =new THREE.Vector3(lhip.x-0.05, lAY,  lhip.z+sw*0.5);
    jointPos['right_ankle']=new THREE.Vector3(rhip.x+0.05, rAY,  rhip.z-sw*0.5);
    ['left_knee','right_knee','left_ankle','right_ankle'].forEach(n => {
      if (jointMeshes[n]&&jointPos[n]) {
        jointMeshes[n].position.copy(jointPos[n]);
        jointMeshes[n].visible=layers.skeleton;
      }
    });
  }
  (window._UPPER_PAIRS||[]).forEach(([a,b])=>_bone(`${a}__${b}`,a,b));
  (window._LOWER_PAIRS||[]).forEach(([a,b])=>_bone(`${a}__${b}`,a,b));
}

function _bone(key,a,b) {
  const bone=boneMeshes[key], pa=jointPos[a], pb=jointPos[b];
  if (!bone||!pa||!pb) { if(bone)bone.visible=false; return; }
  bone.visible = layers.skeleton;
  bone.position.copy(new THREE.Vector3().addVectors(pa,pb).multiplyScalar(0.5));
  const d = new THREE.Vector3().subVectors(pb,pa);
  bone.scale.y = d.length();
  bone.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0), d.normalize());
}

// =============================================================================
// SECTION 6 — Obstacle HUD only (no 3D spheres)
// =============================================================================
const OBS_A = {left: Math.PI/4, center: 0, right: -Math.PI/4};

// =============================================================================
// SECTION 7 — Coins
// =============================================================================
let _ac=null;
function _ding() {
  try {
    if (!_ac) _ac = new(window.AudioContext||window.webkitAudioContext)();
    const o=_ac.createOscillator(), g=_ac.createGain();
    o.connect(g); g.connect(_ac.destination);
    o.frequency.setValueAtTime(880,_ac.currentTime);
    o.frequency.exponentialRampToValueAtTime(1760,_ac.currentTime+0.15);
    g.gain.setValueAtTime(0.25,_ac.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001,_ac.currentTime+0.45);
    o.start(); o.stop(_ac.currentTime+0.45);
  } catch(e) {}
}

function tickCoins(pos) {
  if (Date.now()-_startupMs<3000) return;
  const t=Date.now()*0.001, r2=CONFIG.coins.pickupRadius**2;
  coinMeshes.forEach(c => {
    if (!c.userData.active) return;
    if (_hasWebGL) {
      c.rotation.y += 0.025;
      c.position.y = CONFIG.coins.height + Math.sin(t*3+c.userData.originX)*0.025;
    }
    if (pos) {
      const dx=c.position.x-pos.x, dz=c.position.z-pos.z;
      if (dx*dx+dz*dz<r2) _collectCoin(c);
    }
  });
}

function _collectCoin(c) {
  c.userData.active=false;
  if (_hasWebGL) c.visible=false;
  score+=10; coinsLeft=Math.max(0,coinsLeft-1);
  _ding(); updateGameHUD();
}

function updateGameHUD() {
  const pct=totalCoins>0?(totalCoins-coinsLeft)/totalCoins*100:0;
  _el('score-display').textContent=score;
  _el('top-score').textContent=score;
  _el('coins-remain').textContent=`${coinsLeft} coins remaining`;
  _el('top-coins').textContent=`${totalCoins-coinsLeft}/${totalCoins}`;
  _el('game-prog').style.width=pct+'%';
  if (coinsLeft===0) showBanner('🏆 All coins collected!','var(--green)',4000);
}
updateGameHUD();

// =============================================================================
// SECTION 8 — 2D fallback draw
// =============================================================================
function draw2D() {
  if (!ctx2d) return;
  const W=canvas.width, H=canvas.height, sc=CONFIG.odometry.px_per_m;
  ctx2d.fillStyle='#0d1117'; ctx2d.fillRect(0,0,W,H);

  ctx2d.strokeStyle='#1e242b'; ctx2d.lineWidth=1;
  for(let x=W/2%40;x<W;x+=40){ctx2d.beginPath();ctx2d.moveTo(x,0);ctx2d.lineTo(x,H);ctx2d.stroke();}
  for(let y=H/2%40;y<H;y+=40){ctx2d.beginPath();ctx2d.moveTo(0,y);ctx2d.lineTo(W,y);ctx2d.stroke();}

  const bd=CONFIG.odometry.roomBound*sc;
  ctx2d.strokeStyle='#1e3a5f'; ctx2d.lineWidth=2;
  ctx2d.strokeRect(W/2-bd,H/2-bd,bd*2,bd*2);

  const cx=W/2+rollX*sc, cz=H/2+rollZ*sc;

  if (layers.depth && latestMetrics?.depth_scan?.length) {
    const scan=latestMetrics.depth_scan, n=scan.length;
    const fov=(CONFIG.depth.fovDeg*Math.PI)/180;
    scan.forEach((d,i) => {
      if (d<0.1||d>CONFIG.depth.maxRange) return;
      const ang = -rollHeading + (fov / 2 - (i / (n - 1)) * fov);
      const t=Math.max(0,Math.min(1,1-d/CONFIG.depth.maxRange));
      ctx2d.beginPath();
      ctx2d.arc(cx+Math.sin(ang)*d*sc, cz-Math.cos(ang)*d*sc, 3+t*2, 0, Math.PI*2);
      ctx2d.fillStyle=`rgba(${(30+t*218)|0},${(130-t*130)|0},${(255-t*200)|0},0.85)`;
      ctx2d.fill();
    });
  }

  if (layers.coins) {
    const t=Date.now()*0.001;
    coinMeshes.forEach(c => {
      if (!c.userData.active) return;
      const px=W/2+c.position.x*sc, py=H/2+c.position.z*sc;
      const pulse=0.85+0.15*Math.sin(t*4+c.userData.originX);
      ctx2d.beginPath(); ctx2d.arc(px,py,10*pulse,0,Math.PI*2);
      ctx2d.fillStyle='#ffd700'; ctx2d.fill();
      ctx2d.strokeStyle='#ffaa00'; ctx2d.lineWidth=2; ctx2d.stroke();
    });
  }

  if (layers.rollator) {
    ctx2d.save();
    ctx2d.translate(cx,cz); ctx2d.rotate(rollHeading);
    ctx2d.fillStyle='#778899'; ctx2d.fillRect(-18,-28,36,56);
    ctx2d.fillStyle='#aabbcc'; ctx2d.fillRect(-22,-33,44,7);
    ctx2d.fillStyle='#222233';
    [[-15,-22],[15,-22],[-15,22],[15,22]].forEach(([wx,wz]) => {
      ctx2d.beginPath(); ctx2d.ellipse(wx,wz,5,8,0,0,Math.PI*2); ctx2d.fill();
    });
    ctx2d.fillStyle='#58a6ff';
    ctx2d.beginPath(); ctx2d.moveTo(0,-37); ctx2d.lineTo(-6,-29); ctx2d.lineTo(6,-29);
    ctx2d.closePath(); ctx2d.fill();
    const pOff=CONFIG.skeleton.personOffsetZ*sc;
    ctx2d.beginPath(); ctx2d.arc(0, pOff, 8, 0, Math.PI*2);
    ctx2d.fillStyle='rgba(88,166,255,0.6)'; ctx2d.fill();
    ctx2d.restore();
  }

  ctx2d.fillStyle='#8b949e'; ctx2d.font='10px monospace';
  const src = latestMetrics?.odom_src || '—';
  ctx2d.fillText(
    `pos(${rollX.toFixed(2)}, ${rollZ.toFixed(2)})m  hdg${(rollHeading*180/Math.PI).toFixed(0)}°  src:${src}`,
    12, H-14
  );
}

// =============================================================================
// SECTION 9 — Socket.IO
// =============================================================================
function initSocket() {
  if (typeof io==='undefined') { setTimeout(initSocket,200); return; }
  const s = io({transports:['websocket']});
  s.on('connect',        ()=>{ _el('ros-dot').className='status-dot ok'; _el('ros-label').textContent='ROS2 live'; });
  s.on('disconnect',     ()=>{ _el('ros-dot').className='status-dot';    _el('ros-label').textContent='disconnected'; });
  s.on('metrics_update', d => { latestMetrics=d; _updateMetricsHUD(d); });
  s.on('obs_update',     d => { latestObs=d;     _updateObsHUD(d); });
  s.on('llm_result',     d => { _el('llm-box').textContent=d.analysis||'—'; });
}
setTimeout(initSocket, 100);

function _updateMetricsHUD(d) {
  const lean=d.trunk_lean, sym=d.gait_sym, spd=d.odom_speed??d.speed;
  setText('lean-val',  lean!=null?lean+'°':'—');
  setText('sym-val',   sym !=null?sym +'%':'—');
  setText('speed-val', spd !=null?spd.toFixed(2):'—');
  colorVal('lean-val',  lean,[15,25],false);
  colorVal('sym-val',   sym, [85,70],true);
  colorVal('speed-val', spd, [0.3,99],true);
  const lb=_el('lean-bar');
  if (lean!=null) {
    lb.style.width=Math.min(lean/45*100,100)+'%';
    lb.style.background=lean<15?'var(--green)':lean<25?'var(--amber)':'var(--red)';
  }
  const det=d.sym_detail||{};
  setText('sym-elbow',   det.elbow    !=null?det.elbow   +'%':'—');
  setText('sym-wrist',   det.wrist    !=null?det.wrist   +'%':'—');
  setText('sym-shoulder',det.shoulder !=null?det.shoulder+'%':'—');
  if (d.ros_ok) { _el('ros-dot').className='status-dot ok'; _el('ros-label').textContent='ROS2 live'; }
  if (lean!=null&&lean>25) showBanner('⚠ HIGH LEAN '+lean+'°','var(--red)',2000);
}

function _updateObsHUD(d) {
  const md=d.min_dist, g=d.obs_grid||{};
  setText('obs-val', md!=null?md.toFixed(2)+' m':'—');
  colorVal('obs-val', md,[0.8,0.5],false);
  function sc(id,pfx,v){
    const el=_el(id); if(!el) return;
    el.textContent=pfx+' '+(v!=null?v.toFixed(1)+'m':'—');
    el.className='obs-cell'+(v<0.5?' danger':v<0.8?' warn':'');
  }
  sc('obs-left','L',g.left); sc('obs-center','C',g.center); sc('obs-right','R',g.right);
  if (md!=null&&md<0.5) showBanner('⚠ OBSTACLE '+md.toFixed(2)+'m','var(--red)',2000);
}

// =============================================================================
// SECTION 10 — Render loop
// =============================================================================
function animate() {
  requestAnimationFrame(animate);
  _frameN++;

  if (latestMetrics) {
    applyOdom(latestMetrics);
    if (_hasWebGL && latestMetrics.keypoints) {
      updateSkeleton(latestMetrics.keypoints, latestMetrics.trunk_lean);
    }
    if (_hasWebGL && _frameN%6===0 && latestMetrics.depth_scan) {
      updateDepthArc(latestMetrics.depth_scan);
    }
  }
  if (_frameN%3===0) tickCoins({x:rollX, y:0, z:rollZ});

  if (_hasWebGL) { controls.update(); renderer.render(scene,camera); }
  else draw2D();

  if (_frameN===6) { const l=_el('loading'); if(l) l.style.display='none'; }
}
animate();
setTimeout(()=>{ const l=_el('loading'); if(l) l.style.display='none'; }, 3000);

// =============================================================================
// SECTION 11 — UI controls
// =============================================================================
window.toggleLayer = function(name) {
  layers[name]=!layers[name];
  const btn=_el('btn-'+name); if(btn) btn.className=layers[name]?'btn active':'btn';
  if (!_hasWebGL) return;
  if (name==='skeleton') skeletonGroup.visible=layers.skeleton;
  else if (name==='rollator') {
    rollatorGroup.children.forEach(c => {
      if (c !== skeletonGroup) c.visible = layers.rollator;
    });
  }
  else if (name==='env') {
    envGroup.visible = layers.env;
  }
  else if (name==='depth') {
    depthGroup.visible = layers.depth;
    if (!layers.depth) depthPoints.forEach(m => m.visible = false);
  }
  else if (name==='coins') coinMeshes.forEach(c=>{if(c.userData.active)c.visible=layers.coins;});
};

window.resetCamera = function() {
  if (!_hasWebGL) return;
  camera.position.set(0,4,8); controls.target.set(0,1,0); controls.update();
};

window.resetOdom = function() {
  fetch('/api/reset_odom', {method:'POST'})
    .then(r=>r.json())
    .then(data=>{
      rollX  = data.x  || 0;
      rollZ  = data.z  || 0;
      rollHeading = data.yaw || 0;
      _tgtX = rollX; _tgtZ = rollZ;
      rollatorGroup.position.set(rollX, 0, rollZ);
      rollatorGroup.rotation.y = rollHeading;
      showBanner('📍 Position reset','var(--blue)',2000);
    });
};

window.addCoin = function() {
  const x=(Math.random()-0.5)*CONFIG.odometry.roomBound*1.5;
  const z=(Math.random()-0.5)*CONFIG.odometry.roomBound*1.5;
  if (_hasWebGL) {
    const c=new THREE.Mesh(
      new THREE.CylinderGeometry(0.12,0.12,0.04,24),
      new THREE.MeshStandardMaterial({color:0xffd700,roughness:0.2,metalness:0.9,emissive:0x332200})
    );
    c.position.set(x,CONFIG.coins.height,z); c.castShadow=true;
    c.userData={active:true,originX:x,originZ:z};
    const r=new THREE.Mesh(new THREE.TorusGeometry(0.16,0.02,8,24),
      new THREE.MeshStandardMaterial({color:0xffaa00,roughness:0.3,metalness:0.8}));
    r.rotation.x=Math.PI/2; c.add(r); coinGroup.add(c); coinMeshes.push(c);
  } else {
    coinMeshes.push({position:{x,y:CONFIG.coins.height,z},userData:{active:true,originX:x,originZ:z}});
  }
  totalCoins++; coinsLeft++; updateGameHUD();
};

window.resetGame = function() {
  if (_hasWebGL) coinMeshes.forEach(c=>coinGroup.remove(c));
  coinMeshes.length=0; totalCoins=coinsLeft=score=0;
  CONFIG.coins.positions.forEach(([x,z]) => {
    if (_hasWebGL) {
      const c=new THREE.Mesh(
        new THREE.CylinderGeometry(0.12,0.12,0.04,24),
        new THREE.MeshStandardMaterial({color:0xffd700,roughness:0.2,metalness:0.9,emissive:0x332200})
      );
      c.position.set(x,CONFIG.coins.height,z); c.castShadow=true;
      c.userData={active:true,originX:x,originZ:z};
      const r=new THREE.Mesh(new THREE.TorusGeometry(0.16,0.02,8,24),
        new THREE.MeshStandardMaterial({color:0xffaa00,roughness:0.3,metalness:0.8}));
      r.rotation.x=Math.PI/2; c.add(r); coinGroup.add(c); coinMeshes.push(c);
      totalCoins++; coinsLeft++;
    } else {
      coinMeshes.push({position:{x,y:CONFIG.coins.height,z},userData:{active:true,originX:x,originZ:z}});
      totalCoins++; coinsLeft++;
    }
  });
  _startupMs=Date.now(); updateGameHUD();
  const b=_el('alert-banner'); if(b) b.style.display='none';
};

window.requestLLM = function(v) {
  _el('llm-box').textContent='Requesting…';
  fetch('/api/llm_analysis',{
    method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({use_vision:v, event:v?'ALERT: manual scene analysis':null})
  }).catch(()=>{ _el('llm-box').textContent='Request failed.'; });
};

// =============================================================================
// SECTION 12 — Utils
// =============================================================================
function _el(id)           { return document.getElementById(id); }
function setText(id,v)     { const e=_el(id); if(e) e.textContent=v; }
function colorVal(id,val,thr,hi) {
  const el=_el(id); if(!el||val==null) return;
  const [g,w]=thr;
  el.className='card-value '+(hi?(val>=g?'val-green':val>=w?'val-amber':'val-red')
                                :(val<=g?'val-green':val<=w?'val-amber':'val-red'));
}
function showBanner(msg,bg,ms) {
  const b=_el('alert-banner'); if(!b) return;
  b.textContent=msg; b.style.background=bg; b.style.display='block';
  clearTimeout(_bannerTimer);
  _bannerTimer=setTimeout(()=>{ b.style.display='none'; },ms);
}