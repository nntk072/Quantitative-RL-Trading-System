import assert from 'node:assert/strict';
import test from 'node:test';
import { HtmlValidate } from 'html-validate';
import stylelint from 'stylelint';
import styleConfig from '../stylelint.config.mjs';

test('CSS validation detects invalid declarations', async () => {
  const clean = await stylelint.lint({ code: '.sample { color: #123456; }', config: styleConfig });
  const invalid = await stylelint.lint({ code: '.sample { colr: #xyz; }', config: styleConfig });
  assert.equal(clean.errored, false);
  assert.equal(invalid.errored, true);
  assert.ok(invalid.results[0].warnings.some(w => w.rule === 'property-no-unknown'));
});

test('HTML validation detects malformed markup', async () => {
  const validator = new HtmlValidate();
  const invalid = await validator.validateString('<div><span></div>');
  assert.equal(invalid.valid, false);
});
