import test from "node:test";
import assert from "node:assert/strict";
import { paperOrderTicket, draftPricePnl, draftBand, chartOrderScope, bracketAmount, bracketPrice, tickPrecision, samePriceTick, isPriceOnTick, snapPrice } from "../src/chart/ticket.ts";

const base = { side: "long" as const, type: "market" as const, price: 100, quote: 100,
  qty: 2, step: 0.01, stop: 95, target: 110, reference: 100,
  referenceSide: "long" as const, adaptBracket: false };

test("market, pending and reversed controls share the same bracket distances", () => {
  assert.equal(paperOrderTicket(base).action, "open");
  const short = paperOrderTicket({ ...base, side: "short", type: "stop", price: 98, adaptBracket: true });
  assert.deepEqual([short.action, short.stop_price, short.target_price], ["pending", 103, 88]);
});

test("missing quotes, invalid quantities and invalid brackets are rejected", () => {
  for (const change of [{ quote: 0 }, { qty: 0.015 }, { step: null }, { stop: 101 }, { target: NaN }]) {
    assert.throws(() => paperOrderTicket({ ...base, ...change }));
  }
});

test("draft projection uses side, quantity and contract value", () => {
  assert.equal(draftPricePnl("long", 100, 103, 2, 20), 120);
  assert.equal(draftPricePnl("short", 100, 103, 2, 20), -120);
  assert.equal(draftPricePnl("short", 100, 95, 2, 20), 200);
  assert.equal(draftPricePnl("long", 100, 95, 0, 20), null);
});

test("projection bands clip to the candle pane and work in either direction", () => {
  assert.deepEqual(draftBand(60, -20, 100), { top: 0, height: 60 });
  assert.deepEqual(draftBand(60, 120, 100), { top: 60, height: 40 });
  assert.equal(draftBand(-20, -5, 100), null);
  assert.equal(draftBand(30, 30, 100), null);
});

test("draft identity includes account, interval and case-sensitive local file", () => {
  const scope = chartOrderScope("a", "local_csv", "NQ", "M15", "data/NQ.csv");
  for (const other of [
    chartOrderScope("b", "local_csv", "NQ", "M15", "data/NQ.csv"),
    chartOrderScope("a", "local_csv", "NQ", "H1", "data/NQ.csv"),
    chartOrderScope("a", "local_csv", "NQ", "M15", "data/nq.csv"),
    chartOrderScope("a", "yfinance", "NQ", "M15", ""),
  ]) assert.notEqual(scope, other);
});

test("bracket units convert using contract tick and quantity", () => {
  assert.equal(bracketAmount("ticks", 98, 100, 2, 20, 0.25, -1), 8);
  assert.equal(bracketPrice("ticks", 8, 100, 2, 20, 0.25, -1), 98);
  assert.equal(bracketPrice("points", 2, 100, 2, 20, 0.25, 1), 102);
  assert.equal(bracketPrice("usd", 80, 100, 2, 20, 0.25, -1), 98);
  assert.equal(bracketAmount("usd", 102, 100, 2, 20, null, 1), 80);
  assert.equal(bracketPrice("usd", 9, 100, 2, 20, 0.25, -1), null);
  assert.equal(bracketPrice("usd", 29, 100, 2, 20, 0.25, -1), 99.5);
  assert.equal(bracketPrice("ticks", 8, 100, 2, 20, null, 1), null);
  assert.equal(bracketPrice("usd", 80, 100, 0, 20, 0.25, -1), null);
});

test("published fractional ticks retain their precision", () => {
  assert.equal(tickPrecision(0.001), 3);
  assert.equal(tickPrecision(0.00000001), 8);
  assert.equal(tickPrecision(0.25), 2);
  assert.equal(tickPrecision(null), 0);
  assert.equal(bracketPrice("ticks", 5, 123.46, 1, 1, 0.001, -1), 123.455);
});

test("depth orders match only their own tick", () => {
  assert.equal(samePriceTick(100.01, 100.02, 0.01), false);
  assert.equal(samePriceTick(100.01, 100.01000000001, 0.01), true);
  assert.equal(samePriceTick(100.01, 100.02, null), false);
  assert.equal(samePriceTick(NaN, 100, 0.01), false);
});

test("known price increments reject off-tick entries and snap chart handles", () => {
  assert.equal(isPriceOnTick(20000.13, 0.25), false);
  assert.equal(isPriceOnTick(20000.25, 0.25), true);
  assert.equal(snapPrice(20000.13, 0.25, 2), 20000.25);
  assert.equal(isPriceOnTick(0.00000003, 0.00000001), true);
});
