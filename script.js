/**
 * Feather on Water — Interactive Water Surface
 * CPU ripple heightmap → GPU water rendering via Three.js
 */
import * as THREE from 'three';

// ============================================
// Configuration
// ============================================
const WATER_SIZE = 35;
const WATER_SEG = 200;
const SIM_RES = WATER_SEG + 1; // 1:1 with PlaneGeometry vertices (no float texture needed)
const HEIGHT_SCALE = 1.0;
const DAMPING = 0.993;
const SPEED = 0.34;
const DROP_RAD = 2.5; // in grid cells — tiny ripples
const DROP_STR = 0.06;
const DROP_INTERVAL = 8; // ms — very frequent for smooth trail

// ============================================
// CPU Ripple Simulation
// ============================================
class RippleSim {
    constructor(size) {
        this.size = size;
        this.curr = new Float32Array(size * size);
        this.prev = new Float32Array(size * size);
    }

    addDrop(cx, cy, radius, strength) {
        const s = this.size;
        const ix = Math.floor(cx * (s - 1));
        const iy = Math.floor(cy * (s - 1));
        const r = Math.ceil(radius);
        for (let y = -r; y <= r; y++) {
            for (let x = -r; x <= r; x++) {
                const px = ix + x, py = iy + y;
                if (px < 0 || px >= s || py < 0 || py >= s) continue;
                const d2 = (x * x + y * y) / (radius * radius);
                if (d2 < 4.0) {
                    this.curr[py * s + px] -= strength * Math.exp(-d2 * 1.5);
                }
            }
        }
    }

    step() {
        const s = this.size;
        const c = this.curr, p = this.prev;
        const next = this.prev; // reuse prev buffer as output

        for (let y = 1; y < s - 1; y++) {
            for (let x = 1; x < s - 1; x++) {
                const i = y * s + x;
                const lap = c[i - 1] + c[i + 1] + c[i - s] + c[i + s] - 4.0 * c[i];
                next[i] = (2.0 * c[i] - p[i] + SPEED * lap) * DAMPING;
            }
        }

        // Swap: prev becomes the new result, curr becomes old
        this.prev = this.curr;
        this.curr = next;
    }

    applyToGeometry(posAttr, normAttr, heightScale) {
        const s = this.size;
        const cur = this.curr;
        const pos = posAttr.array;
        const norm = normAttr.array;
        const slopeScale = heightScale * 8.0;

        for (let y = 1; y < s - 1; y++) {
            for (let x = 1; x < s - 1; x++) {
                const i = y * s + x;
                const pIdx = i * 3;
                pos[pIdx + 1] = cur[i] * heightScale;

                const dx = (cur[i - 1] - cur[i + 1]) * slopeScale;
                const dz = (cur[i - s] - cur[i + s]) * slopeScale;
                const invLen = 1.0 / Math.hypot(dx, 1.0, dz);
                norm[pIdx]     = dx * invLen;
                norm[pIdx + 1] = invLen;
                norm[pIdx + 2] = dz * invLen;
            }
        }

        posAttr.needsUpdate = true;
        normAttr.needsUpdate = true;
    }
}

// ============================================
// Shader Sources
// ============================================

const WATER_VERT = `
varying vec2 vUv;
varying vec3 vN, vWP;
varying float vH;

void main(){
    vUv = uv;
    vH = position.y;
    vN = normalize(mat3(modelMatrix) * normal);
    vWP = (modelMatrix * vec4(position, 1.0)).xyz;

    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

const WATER_FRAG = `
uniform vec3 uCamPos, uLightDir;
uniform float uTime;
varying vec2 vUv;
varying vec3 vN, vWP;
varying float vH;

void main(){
    vec3 N = normalize(vN);
    vec3 V = normalize(uCamPos - vWP);
    vec3 L = normalize(uLightDir);

    // Fresnel effect
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 4.0);
    fresnel = mix(0.04, 0.95, fresnel);

    // Sky reflection
    vec3 R = reflect(-V, N);
    float skyG = clamp(R.y * 0.8 + 0.3, 0.0, 1.0);
    vec3 sky = mix(vec3(0.035, 0.055, 0.12), vec3(0.1, 0.17, 0.32), skyG);
    // Add subtle warm horizon
    sky += vec3(0.06, 0.03, 0.02) * pow(1.0 - abs(R.y), 8.0);

    // Dual specular highlights
    vec3 H1 = normalize(L + V);
    float spec1 = pow(max(dot(N, H1), 0.0), 512.0) * 1.5;
    vec3 L2 = normalize(vec3(-0.6, 0.5, -0.7));
    vec3 H2 = normalize(L2 + V);
    float spec2 = pow(max(dot(N, H2), 0.0), 256.0) * 0.5;

    // Water body color
    vec3 deep = vec3(0.012, 0.035, 0.08);
    vec3 shallow = vec3(0.05, 0.16, 0.25);
    vec3 wc = mix(deep, shallow, clamp(0.5 + vH * 4.0, 0.0, 1.0));

    // Subtle animated caustics
    float cx = sin(vUv.x * 50.0 + uTime * 1.2) * sin(vUv.y * 45.0 - uTime * 0.9);
    float cy = sin(vUv.x * 38.0 - uTime * 0.7) * sin(vUv.y * 55.0 + uTime * 1.1);
    float caust = max((cx + cy) * 0.5, 0.0);
    wc += vec3(0.03, 0.08, 0.12) * caust * 0.6;

    // Combine
    vec3 col = mix(wc, sky, fresnel);
    col += vec3(1.0, 0.97, 0.93) * (spec1 + spec2);

    // Vignette
    float vig = 1.0 - smoothstep(0.3, 0.9, length(vUv - 0.5));
    col *= mix(0.4, 1.0, vig);

    // Filmic tone mapping
    col = col / (col + 0.7);
    col = pow(col, vec3(0.92));

    gl_FragColor = vec4(col, 1.0);
}`;

// ============================================
// Globals
// ============================================
let renderer, scene, camera, clock;
let sim; // RippleSim
let waterMesh, waterMaterial;
let particleSystem;
let raycaster, waterPlane;
let cursorEl;

const mouse = { x: -9999, y: -9999, active: false };
const sm = { x: -9999, y: -9999 }; // smoothed mouse
const psm = { x: 0, y: 0 }; // previous smooth
let lastDropTime = 0;
let hasInteracted = false;

// ============================================
// Init
// ============================================
function init() {
    clock = new THREE.Clock();
    cursorEl = document.getElementById('cursor-glow');

    renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0x030810);
    document.body.prepend(renderer.domElement);

    camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 100);
    camera.position.set(0, 9, 7);
    camera.lookAt(0, 0, -1);

    scene = new THREE.Scene();
    raycaster = new THREE.Raycaster();
    waterPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);

    // CPU simulation
    sim = new RippleSim(SIM_RES);

    initWater();
    initParticles();
    bindEvents();
    animate();
}

// ============================================
// Water Surface
// ============================================
function initWater() {
    const geom = new THREE.PlaneGeometry(WATER_SIZE, WATER_SIZE, WATER_SEG, WATER_SEG);
    geom.rotateX(-Math.PI / 2);

    waterMaterial = new THREE.ShaderMaterial({
        vertexShader: WATER_VERT,
        fragmentShader: WATER_FRAG,
        uniforms: {
            uTime: { value: 0 },
            uCamPos: { value: camera.position.clone() },
            uLightDir: { value: new THREE.Vector3(0.4, 0.8, 0.3).normalize() }
        },
        side: THREE.DoubleSide
    });
    waterMesh = new THREE.Mesh(geom, waterMaterial);
    scene.add(waterMesh);
}

// ============================================
// Particles
// ============================================
function initParticles() {
    const count = 100;
    const geom = new THREE.BufferGeometry();
    const pos = new Float32Array(count * 3);
    const sizes = new Float32Array(count);
    const alphas = new Float32Array(count);
    const spread = WATER_SIZE * 0.38;

    for (let i = 0; i < count; i++) {
        pos[i * 3]     = (Math.random() - 0.5) * spread * 2;
        pos[i * 3 + 1] = 0.08;
        pos[i * 3 + 2] = (Math.random() - 0.5) * spread * 2;
        sizes[i] = 2.0 + Math.random() * 4.0;
        alphas[i] = 0.12 + Math.random() * 0.3;
    }
    geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geom.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));
    geom.setAttribute('aAlpha', new THREE.BufferAttribute(alphas, 1));

    const mat = new THREE.ShaderMaterial({
        vertexShader: `
            attribute float aSize, aAlpha;
            uniform float uTime;
            varying float vAlpha;
            void main(){
                vAlpha = aAlpha;
                vec3 p = position;
                p.y += sin(uTime * 0.5 + position.x * 0.4) * 0.06
                     + cos(uTime * 0.35 + position.z * 0.3) * 0.04;
                vec4 mv = modelViewMatrix * vec4(p, 1.0);
                gl_PointSize = aSize * (280.0 / -mv.z);
                gl_Position = projectionMatrix * mv;
            }`,
        fragmentShader: `
            varying float vAlpha;
            void main(){
                vec2 c = gl_PointCoord - vec2(0.5);
                float r = length(c) * 2.0;
                if(r > 1.0) discard;
                float glow = smoothstep(1.0, 0.0, r) * vAlpha * 0.4;
                gl_FragColor = vec4(0.35, 0.65, 1.0, glow);
            }`,
        transparent: true,
        depthWrite: false,
        depthTest: false,
        blending: THREE.AdditiveBlending,
        uniforms: { uTime: { value: 0 } }
    });
    particleSystem = new THREE.Points(geom, mat);
    scene.add(particleSystem);
}


// ============================================
// Cursor & Interaction
// ============================================
function getInteractionScale() {
    const w = window.innerWidth;
    const isCoarse = window.matchMedia('(pointer: coarse)').matches;

    if (w <= 600) {
        // Phones
        return { rad: 0.38, str: 0.32, tapMul: 0.48 };
    }
    if (w <= 1024 || isCoarse) {
        // ~8" tablets, small displays, and coarse-pointer touch screens
        return { rad: 0.44, str: 0.38, tapMul: 0.55 };
    }
    // Desktop / PC (unchanged)
    return { rad: 1.0, str: 1.0, tapMul: 1.3 };
}

function dropAtNDC(nx, ny, radius, strength) {
    raycaster.setFromCamera(new THREE.Vector2(nx, ny), camera);
    const hit = new THREE.Vector3();
    if (raycaster.ray.intersectPlane(waterPlane, hit)) {
        const uvx = (hit.x + WATER_SIZE / 2) / WATER_SIZE;
        const uvy = (hit.z + WATER_SIZE / 2) / WATER_SIZE;
        if (uvx > 0.01 && uvx < 0.99 && uvy > 0.01 && uvy < 0.99) {
            sim.addDrop(uvx, uvy, radius, strength);
        }
    }
}

function updateCursor(dt) {
    if (!mouse.active) return;

    const { rad, str: strScale } = getInteractionScale();
    const mx = mouse.x;
    const my = mouse.y;
    const dx = mx - psm.x;
    const dy = my - psm.y;
    const dist = Math.hypot(dx, dy);

    // If there is meaningful movement, fill in the gaps for continuous interaction
    if (dist > 0.005) {
        const steps = Math.max(1, Math.floor(dist * 60)); // density of drops
        const str = Math.min(dist * 2.5 + 0.008, DROP_STR) * strScale;
        for (let i = 1; i <= steps; i++) {
            const ix = psm.x + dx * (i / steps);
            const iy = psm.y + dy * (i / steps);
            dropAtNDC(ix, iy, DROP_RAD * rad, str);
        }
    } else {
        // Stationary or very slow movement
        const now = performance.now();
        if (now - lastDropTime > DROP_INTERVAL) {
            dropAtNDC(mx, my, DROP_RAD * rad, 0.01 * strScale);
            lastDropTime = now;
        }
    }

    psm.x = mx;
    psm.y = my;
}

// ============================================
// Events
// ============================================
function bindEvents() {
    const toNDC = (clientX, clientY) => ({
        nx: (clientX / window.innerWidth) * 2 - 1,
        ny: -(clientY / window.innerHeight) * 2 + 1
    });

    const onMove = (nx, ny, clientX, clientY) => {
        mouse.x = nx; mouse.y = ny;

        // Update CSS cursor glow instantly independent of frame rate
        cursorEl.style.left = clientX + 'px';
        cursorEl.style.top  = clientY + 'px';

        if (!mouse.active) {
            mouse.active = true;
            psm.x = nx;
            psm.y = ny;
            cursorEl.classList.add('visible');
        }
    };

    window.addEventListener('mousemove', e => {
        const { nx, ny } = toNDC(e.clientX, e.clientY);
        onMove(nx, ny, e.clientX, e.clientY);
    });
    window.addEventListener('mousedown', e => {
        const { nx, ny } = toNDC(e.clientX, e.clientY);
        const { str, tapMul } = getInteractionScale();
        dropAtNDC(nx, ny, DROP_RAD * tapMul, DROP_STR * str);
    });
    window.addEventListener('mouseleave', () => { mouse.active = false; cursorEl.classList.remove('visible'); });

    window.addEventListener('touchstart', e => {
        if (e.touches.length > 0) {
            const t = e.touches[0];
            const { nx, ny } = toNDC(t.clientX, t.clientY);
            const { str, tapMul } = getInteractionScale();
            onMove(nx, ny, t.clientX, t.clientY);
            dropAtNDC(nx, ny, DROP_RAD * tapMul, DROP_STR * str);
        }
    }, { passive: true });
    window.addEventListener('touchmove', e => {
        if (e.touches.length > 0) {
            const t = e.touches[0];
            const { nx, ny } = toNDC(t.clientX, t.clientY);
            onMove(nx, ny, t.clientX, t.clientY);
        }
    }, { passive: true });
    window.addEventListener('touchend', () => { mouse.active = false; cursorEl.classList.remove('visible'); });
    window.addEventListener('touchcancel', () => { mouse.active = false; cursorEl.classList.remove('visible'); });

    window.addEventListener('resize', () => {
        camera.aspect = window.innerWidth / window.innerHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(window.innerWidth, window.innerHeight);
    });
}

// ============================================
// Animation Loop
// ============================================
function animate() {
    requestAnimationFrame(animate);
    const dt = Math.min(clock.getDelta(), 0.05);
    const t = clock.getElapsedTime();

    // Rare ambient drip for life
    if (Math.random() < 0.001) {
        sim.addDrop(0.2 + Math.random() * 0.6, 0.2 + Math.random() * 0.6, DROP_RAD * 0.6, 0.008 + Math.random() * 0.01);
    }

    updateCursor(dt);

    // Step simulation (CPU) and update mesh vertices directly
    sim.step();
    sim.applyToGeometry(
        waterMesh.geometry.attributes.position,
        waterMesh.geometry.attributes.normal,
        HEIGHT_SCALE
    );

    // Update water uniforms
    waterMaterial.uniforms.uTime.value = t;
    waterMaterial.uniforms.uCamPos.value.copy(camera.position);

    // Gentle camera breathing
    camera.position.y = 9 + Math.sin(t * 0.15) * 0.12;
    camera.position.x = Math.sin(t * 0.08) * 0.15;

    // Particles
    particleSystem.material.uniforms.uTime.value = t;

    renderer.render(scene, camera);
}

// ============================================
// Start
// ============================================
init();
