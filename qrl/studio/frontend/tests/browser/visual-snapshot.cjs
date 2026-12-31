/* Compare a stable, text-free chart control against reviewed Chromium snapshots. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

async function checkDrawingControl(page, theme, output) {
  for (let index = 0; index < 3; index++) {
    await checkControl(page, theme, output, index);
  }
}

async function checkControl(page, theme, output, index) {
  const button = page.locator('.drawing-rail button').nth(index);
  await button.waitFor();
  const actual = await button.screenshot({ animations: 'disabled' });
  const directory = path.join(__dirname, 'snapshots');
  const name = 'drawing-control-' + theme + '-' + index + '.png';
  const baseline = path.join(directory, name);
  fs.writeFileSync(path.join(output, name), actual);
  if (process.env.QRL_UPDATE_VISUAL_BASELINE === '1') {
    fs.mkdirSync(directory, { recursive: true });
    fs.writeFileSync(baseline, actual);
    return;
  }
  assert.ok(fs.existsSync(baseline), 'Missing visual baseline: ' + baseline);
  const expected = fs.readFileSync(baseline);
  const difference = await page.evaluate(async ({ actual, expected }) => {
    async function pixels(data) {
      const image = new Image();
      image.src = 'data:image/png;base64,' + data;
      await image.decode();
      const canvas = document.createElement('canvas');
      canvas.width = image.width;
      canvas.height = image.height;
      const context = canvas.getContext('2d');
      context.drawImage(image, 0, 0);
      return { width: image.width, height: image.height, data: context.getImageData(0, 0, image.width, image.height).data };
    }
    const a = await pixels(actual), b = await pixels(expected);
    if (a.width !== b.width || a.height !== b.height) return 1;
    let changed = 0;
    for (let i = 0; i < a.data.length; i += 4) {
      if ([0, 1, 2, 3].some(c => Math.abs(a.data[i + c] - b.data[i + c]) > 20)) changed++;
    }
    return changed / (a.width * a.height);
  }, { actual: actual.toString('base64'), expected: expected.toString('base64') });
  assert.ok(difference <= 0.03, 'Drawing control visual difference: ' + (difference * 100).toFixed(2) + '%');
}

module.exports = { checkDrawingControl };
