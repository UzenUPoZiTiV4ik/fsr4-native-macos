// An original chronophotograph: shade three poses, then print them on a glyph grid.
// Coordinates are in a camera plane; each volume also has a depth for occlusion.
(() => {
  const poses = [
    {
      hip: [110, 130], shoulder: [131, 62],
      farKnee: [75, 174], farAnkle: [34, 142], farToe: [21, 135],
      nearKnee: [138, 181], nearAnkle: [113, 237], nearToe: [133, 242],
      farElbow: [96, 94], farHand: [94, 123],
      nearElbow: [151, 98], nearHand: [177, 65],
      origin: [10, 43], scale: 0.98, exposure: 0.58,
    },
    {
      hip: [107, 131], shoulder: [137, 63],
      farKnee: [68, 174], farAnkle: [32, 187], farToe: [21, 178],
      nearKnee: [151, 158], nearAnkle: [150, 216], nearToe: [171, 223],
      farElbow: [153, 98], farHand: [181, 73],
      nearElbow: [103, 99], nearHand: [99, 130],
      origin: [172, 29], scale: 1.1, exposure: 0.85,
    },
    {
      hip: [103, 135], shoulder: [138, 65],
      farKnee: [68, 180], farAnkle: [18, 158], farToe: [10, 141],
      nearKnee: [159, 121], nearAnkle: [172, 177], nearToe: [195, 183],
      farElbow: [158, 101], farHand: [189, 68],
      nearElbow: [91, 88], nearHand: [78, 122],
      origin: [349, 18], scale: 1.47, exposure: 1,
    },
  ];

  function pointAt(start, end, t) {
    return [start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t];
  }

  function shift(point, x, y) {
    return [point[0] + x, point[1] + y];
  }

  function buildFigure(pose) {
    const volumes = [];

    function volume(start, end, radius, overlap, depth, thickness, ink = 1) {
      const dx = end[0] - start[0];
      const dy = end[1] - start[1];
      const length = Math.hypot(dx, dy);
      const axisX = dx / length;
      const axisY = dy / length;
      const major = length * 0.5 + overlap;
      const center = pointAt(start, end, 0.5);
      const extentX = Math.hypot(major * axisX, radius * axisY);
      const extentY = Math.hypot(major * axisY, radius * axisX);
      volumes.push({ center, axisX, axisY, major, radius, depth, thickness, ink,
        left: center[0] - extentX, right: center[0] + extentX,
        top: center[1] - extentY, bottom: center[1] + extentY });
    }

    function leg(hip, knee, ankle, toe, depth) {
      volume(hip, pointAt(hip, knee, 0.77), 14.5, 8, depth, 11, 0.74);
      volume(pointAt(hip, knee, 0.34), knee, 11.0, 6, depth + 1, 9);
      volume(shift(knee, -1, -2), shift(knee, 2, 3), 7.8, 6, depth + 1.5, 7.5);
      volume(knee, pointAt(knee, ankle, 0.72), 8.6, 4, depth, 7.8);
      volume(pointAt(knee, ankle, 0.32), ankle, 5.4, 4, depth, 5.7);
      volume(shift(ankle, -3, 1), toe, 6, 5, depth + 1, 6, 1.09);
      volume(shift(ankle, -5, 5), shift(toe, 1, 3), 2.3, 3.5, depth + 2, 4, 1.17);
    }

    function arm(shoulder, elbow, fist, depth) {
      volume(shoulder, pointAt(shoulder, elbow, 0.69), 10.8, 5, depth, 8);
      volume(pointAt(shoulder, elbow, 0.25), elbow, 7.5, 5, depth + 1, 6.5);
      volume(elbow, pointAt(elbow, fist, 0.72), 6.4, 4.2, depth + 1, 5.6);
      volume(pointAt(elbow, fist, 0.37), fist, 4.2, 3, depth + 1, 4.4);
      volume(pointAt(elbow, fist, 0.88), shift(fist, 2, -3), 5.2, 3.8, depth + 2, 5.3);
      volume(shift(fist, -3, -3), shift(fist, 2, -6), 3.4, 2, depth + 2, 4.1);
    }

    const hip = pose.hip;
    const shoulder = pose.shoulder;
    leg(shift(hip, 3, -1), pose.farKnee, pose.farAnkle, pose.farToe, -14);
    arm(shift(shoulder, 4, -1), pose.farElbow, pose.farHand, -14);
    volume(shift(hip, -4, -9), shift(hip, 2, 5), 15.6, 7, 0, 11.6, 0.75);
    volume(shift(hip, 0, -2), pointAt(hip, shoulder, 0.74), 14.3, 7, 1, 13, 0.93);
    volume(pointAt(hip, shoulder, 0.46), shift(shoulder, 0, -1), 18.7, 8, 1, 15.3);
    volume(shift(shoulder, -3, -6), shift(shoulder, 14, -22), 8.4, 5, 2, 8.1);

    const head = shift(shoulder, 15, -34);
    volume(shift(head, -4, -8), shift(head, 3, 5), 11.8, 6, 3, 10.2);
    volume(shift(head, -3, -10), shift(head, -2, -3), 12.4, 6.1, 4, 10.5, 0.68);
    volume(shift(head, 4, -4), shift(head, 8, 10), 7.8, 4, 4, 8.1);
    volume(shift(head, 9, -4), shift(head, 15, 2), 3.1, 2.4, 4, 3.8);
    volume(shift(head, 11, 5), shift(head, 8, 11), 4.6, 2.2, 4, 5);
    volume(shift(head, -3, -2), shift(head, -2, 2), 2.6, 2, 12, 2.6);

    leg(shift(hip, -1, 2), pose.nearKnee, pose.nearAnkle, pose.nearToe, 12);
    // The hem separates a dark running short from the lit quadriceps.
    volume(shift(hip, -1, 1), pointAt(hip, pose.nearKnee, 0.39), 15, 6, 16, 11, 0.72);
    arm(shift(shoulder, -3, 0), pose.nearElbow, pose.nearHand, 16);
    return volumes;
  }

  function surfaceAt(volumes, x, y) {
    let front = -Infinity;
    let light = 0;
    for (const part of volumes) {
      if (x < part.left || x > part.right || y < part.top || y > part.bottom) continue;
      const dx = x - part.center[0];
      const dy = y - part.center[1];
      const axial = (dx * part.axisX + dy * part.axisY) / part.major;
      const cross = (-dx * part.axisY + dy * part.axisX) / part.radius;
      const cap = 1 - axial * axial - cross * cross;
      if (cap <= 0) continue;
      const height = Math.sqrt(cap);
      const depth = part.depth + part.thickness * height;
      if (depth < front) continue;
      front = depth;
      const alongNormal = axial * part.radius / part.major;
      const nx = alongNormal * part.axisX - cross * part.axisY;
      const ny = alongNormal * part.axisY + cross * part.axisX;
      const nz = height * part.radius / part.thickness;
      const unit = Math.hypot(nx, ny, nz);
      const diffuse = Math.max(0, (-0.54 * nx - 0.57 * ny + 0.62 * nz) / unit);
      const rim = Math.pow(1 - height, 2) * 0.22;
      const occlusion = part.depth < -8 ? 0.75 : 1;
      light = Math.min(1, (0.21 + 0.79 * diffuse + rim) * part.ink * occlusion);
    }
    return front === -Infinity ? null : light;
  }

  function hash(x, y, seed) {
    let bits = Math.imul(x + 57, 374761393) + Math.imul(y + seed, 668265263);
    bits = Math.imul(bits ^ (bits >>> 13), 1274126177);
    return ((bits ^ (bits >>> 16)) >>> 0) / 4294967296;
  }

  window.motionPlate = function motionPlate() {
    const width = 680;
    const height = 317;
    const canvas = document.createElement("canvas");
    canvas.width = width * 3;
    canvas.height = height * 3;
    const context = canvas.getContext("2d");
    context.scale(3, 3);
    context.textAlign = "center";
    context.textBaseline = "middle";
    const alphabet = [".:", ":=", "+;", "r7", "1v/", "z2x", "5SX", "49Z", "#8B", "@M#"];

    for (const [index, pose] of poses.entries()) {
      const volumes = buildFigure(pose);
      const pitchX = 4.25;
      const pitchY = 4.85;
      const tint = index === 1 ? "229,255,148" : "250,249,224";
      context.font = "600 6.4px Menlo, monospace";
      for (let row = 0; row * pitchY < height; row++) {
        const y = row * pitchY;
        for (let col = 0; col * pitchX < width; col++) {
          const x = col * pitchX;
          const bodyX = (x - pose.origin[0]) / pose.scale;
          const bodyY = (y - pose.origin[1]) / pose.scale;
          const tone = surfaceAt(volumes, bodyX, bodyY);
          if (tone === null) continue;
          const noise = hash(col, row, index + 33);
          const density = Math.max(0, Math.min(1, tone + (noise - 0.5) * 0.15));
          const glyphs = alphabet[Math.min(9, Math.floor(density * 10))];
          const glyph = glyphs[Math.floor(hash(col, row, 23) * glyphs.length)];
          const alpha = pose.exposure * (0.45 + density * 0.55);
          const reversedInk = density > 0.76 && (noise > 0.43 || density > 0.9);
          const ground = reversedInk ? 0.91 : Math.max(0, density - 0.34) * 0.95;
          context.fillStyle = `rgba(${tint},${ground * pose.exposure})`;
          context.fillRect(x - pitchX * 0.47, y - pitchY * 0.46, pitchX * 0.94, pitchY * 0.93);
          context.fillStyle = reversedInk ? "rgba(38,49,219,.63)" : `rgba(${tint},${alpha})`;
          context.fillText(glyph, x, y + 0.3);
        }
      }
    }
    return canvas.toDataURL("image/png");
  };
})();
