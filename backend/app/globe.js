// Orthographic projection of a bundled equirectangular Natural Earth map.
class Atlas {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.radians = Math.PI / 180;
    this.heat = true;
    this.home();
    const image = new Image();
    image.onload = () => {
      const scratch = document.createElement("canvas");
      scratch.width = 2880;
      scratch.height = 1440;
      const g = scratch.getContext("2d");
      g.drawImage(image, 0, 0, scratch.width, scratch.height);
      this.texture = g.getImageData(0, 0, scratch.width, scratch.height).data;
      this.draw();
    };
    image.onerror = () => {
      canvas.setAttribute("aria-label", "Map file missing");
    };
    image.src = "/earth.svg";
    canvas.onpointerdown = (e) => {
      if (this.drag || e.button !== 0) return;
      canvas.setPointerCapture(e.pointerId);
      this.drag = e;
    };
    canvas.onpointermove = (e) => {
      if (this.drag?.pointerId !== e.pointerId) return;
      const k = 135 / canvas.clientWidth;
      this.move((this.drag.clientX - e.clientX) * k, (e.clientY - this.drag.clientY) * k);
      this.drag = e;
    };
    canvas.onlostpointercapture = () => {
      this.drag = null;
      this.draw();
    };
    canvas.onkeydown = (e) => {
      const step = {
        ArrowUp: [0, 10],
        ArrowDown: [0, -10],
        ArrowRight: [10, 0],
        ArrowLeft: [-10, 0],
      }[e.key];
      if (step) {
        e.preventDefault();
        this.move(...step);
      }
      if (e.key === "Home") {
        e.preventDefault();
        this.home();
      }
    };
  }
  set(result, index = 0) {
    this.result = result;
    this.index = index;
    this.home();
  }
  home() {
    const pt = this.result?.places[this.index];
    this.lon = pt?.longitude ?? 18;
    this.lat = pt?.latitude ?? 24;
    this.draw();
  }
  move(dx, dy) {
    this.lon = ((this.lon + dx + 540) % 360) - 180;
    this.lat = Math.max(-90, Math.min(90, this.lat + dy));
    this.draw();
  }
  draw() {
    if (!this.texture || this.pending) return;
    this.pending = requestAnimationFrame(() => {
      this.pending = null;
      this.paint();
    });
  }
  paint() {
    const n = this.drag ? 300 : 800,
      r = n / 2 - 2;
    const g = this.ctx,
      rad = this.radians,
      s = Math.sin(this.lat * rad),
      c = Math.cos(this.lat * rad);
    if (this.canvas.width !== n) this.canvas.width = this.canvas.height = n;
    const img = g.createImageData(n, n),
      a = img.data,
      src = this.texture;
    for (let j = 0; j < n; j++) {
      const y = (n / 2 - j - 0.5) / r,
        yy = 1 - y * y;
      for (let i = 0; i < n; i++) {
        const x = (i + 0.5 - n / 2) / r;
        if (x * x > yy) continue;
        const z = Math.sqrt(yy - x * x);
        const lat = Math.asin(Math.min(1, Math.max(-1, y * c + z * s))) / rad;
        const lon = (this.lon + Math.atan2(x, z * c - y * s) / rad + 540) % 360;
        const k = 4 * (Math.min(1439, Math.floor((90 - lat) * 8)) * 2880 + Math.floor(lon * 8));
        const land = (src[k + 3] / 255) * Math.max(0, (src[k] - 20) / 46);
        const grid =
          Math.max(Math.abs((lon % 15) - 7.5), Math.abs(((lat + 90) % 15) - 7.5)) > 7.42 ? 10 : 0;
        const light = 0.72 + 0.26 * z + 0.16 * (y - x),
          rim = 65 * (1 - z) ** 3,
          p = 4 * (j * n + i);
        a[p] = (10 + land * 49 + grid) * light + rim * 0.52;
        a[p + 1] = (37 + land * 85 + grid) * light + rim;
        a[p + 2] = (44 + land * 68 + grid) * light + rim;
        a[p + 3] = 255;
      }
    }
    g.putImageData(img, 0, 0);
    if (!this.result) return;
    const project = (lat, lon) => {
      const t = lat * rad,
        d = (lon - this.lon) * rad,
        b = Math.cos(t);
      if (s * Math.sin(t) + c * b * Math.cos(d) < 0) return null;
      return [n / 2 + r * b * Math.sin(d), n / 2 - r * (c * Math.sin(t) - s * b * Math.cos(d))];
    };
    const circle = (x, y, size) => {
      g.beginPath();
      g.arc(x, y, size, 0, Math.PI * 2);
    };
    g.save();
    circle(n / 2, n / 2, r);
    g.clip();
    if (this.heat) {
      const peak = Math.max(...this.result.heat.map((h) => h[2]));
      for (const [lat, lon, value] of this.result.heat) {
        const pt = project(lat, lon);
        if (!pt) continue;
        const [x, y] = pt,
          size = n * 0.085;
        const grad = g.createRadialGradient(x, y, 0, x, y, size);
        grad.addColorStop(0, "#fff9a1");
        grad.addColorStop(0.32, "#ffa545");
        grad.addColorStop(1, "#ed562000");
        g.globalAlpha = Math.sqrt(value / peak) * 0.84;
        g.fillStyle = grad;
        g.fillRect(x - size, y - size, size * 2, size * 2);
      }
    }
    g.restore();
    const place = this.result.places[this.index],
      pt = project(place.latitude, place.longitude);
    if (!pt) return;
    g.strokeStyle = "#fff";
    g.lineWidth = n * 0.003;
    circle(...pt, n * 0.021);
    g.stroke();
    circle(...pt, n * 0.01);
    g.fillStyle = "#061e20";
    g.fill();
    g.stroke();
  }
}
