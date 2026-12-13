# Simulation · `backtest.cross_validation.strategies.macd_strategy`

This page contains 10 public callable records owned by `simulation.backtest.cross_validation.strategies.macd_strategy`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `EMAMACDStrategy`

**Kind:** class · **Status:** stable · **Owner:** `simulation.backtest.cross_validation.strategies.macd_strategy`

**Purpose:** Backtrader implementation of the MACD + EMA50 baseline strategy.

**Exact API:** {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.EMAMACDStrategy` · **Source:** [simulation/backtest/cross_validation/strategies/macd_strategy.py:121](../../../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L121)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = EMAMACDStrategy()
```

**Lifecycle context:** Backtrader implementation of the MACD + EMA50 baseline strategy.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `MACDStrategy`

**Kind:** class · **Status:** stable · **Owner:** `simulation.backtest.cross_validation.strategies.macd_strategy`

**Purpose:** Backtrader implementation of the MACD baseline strategy.

**Exact API:** {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy` · **Source:** [simulation/backtest/cross_validation/strategies/macd_strategy.py:6](../../../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L6)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = MACDStrategy()
```

**Lifecycle context:** Backtrader implementation of the MACD baseline strategy.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `EMAMACDStrategy.log`

**Kind:** method · **Status:** stable · **Owner:** `simulation.backtest.cross_validation.strategies.macd_strategy`

**Purpose:** Print ``txt`` prefixed by the date when printing is enabled.

**Exact API:** {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.EMAMACDStrategy.log` · **Source:** [simulation/backtest/cross_validation/strategies/macd_strategy.py:169](../../../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L169)

**Inputs and outputs:**

- **Args:**

  ```text
  txt: Message to print.
  dt: Date or datetime shown before the message; defaults to the current bar's date.
  doprint: Print even when the ``printlog`` parameter is false.
  ```

**Observed usage:**

1. [production caller: `notify_order`](../../../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L192)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
        if order.status in [order.Submitted, order.Accepted]:
            return

        if order.status in [order.Completed]:
            if order.isbuy():
                self.log(
                    f"BUY EXECUTED, Price: {order.executed.price:.2f}, "
                    f"Cost: {order.executed.value:.2f}, "
                    f"Comm: {order.executed.comm:.2f}"
                )
                self.position = 1
            else:
                self.log(
                    f"SELL EXECUTED, Price: {order.executed.price:.2f}, "
                    f"Cost: {order.executed.value:.2f}, "
# … caller assertions omitted …
```

2. [production caller: `next`](../../../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L229)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        )

        if self.position == 0:
            if self.cooldown_counter == 0:
                if self.dataclose[0] > self.ema50[0] and bullish_cross:
                    self.log(f"BUY CREATE, {self.dataclose[0]:.2f}")
                    self.order = self.buy()
                    self.position = 1
                elif self.dataclose[0] < self.ema50[0] and bearish_cross:
                    self.log(f"SELL CREATE, {self.dataclose[0]:.2f}")
                    self.order = self.sell()
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `EMAMACDStrategy.next`

**Kind:** method · **Status:** stable · **Owner:** `simulation.backtest.cross_validation.strategies.macd_strategy`

**Purpose:** Evaluate the EMA and MACD crossover on the current bar and trade when eligible.

**Exact API:** {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.EMAMACDStrategy.next` · **Source:** [simulation/backtest/cross_validation/strategies/macd_strategy.py:211](../../../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L211)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = EMAMACDStrategy(...)
result = instance.next()
```

**Lifecycle context:** This callable participates in `EMAMACDStrategy`: Backtrader implementation of the MACD + EMA50 baseline strategy. Related public lifecycle methods: {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.EMAMACDStrategy.log`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.EMAMACDStrategy.notify_order`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.EMAMACDStrategy.next`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `EMAMACDStrategy.notify_order`

**Kind:** method · **Status:** stable · **Owner:** `simulation.backtest.cross_validation.strategies.macd_strategy`

**Purpose:** Update the pending-order marker and tracked position when the broker reports a status.

**Exact API:** {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.EMAMACDStrategy.notify_order` · **Source:** [simulation/backtest/cross_validation/strategies/macd_strategy.py:181](../../../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L181)

**Inputs and outputs:**

- **Args:**

  ```text
  order: Backtrader order whose status changed; ``Submitted`` and ``Accepted`` are ignored.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = EMAMACDStrategy(...)
result = instance.notify_order(order=...)
```

**Lifecycle context:** This callable participates in `EMAMACDStrategy`: Backtrader implementation of the MACD + EMA50 baseline strategy. Related public lifecycle methods: {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.EMAMACDStrategy.log`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.EMAMACDStrategy.notify_order`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.EMAMACDStrategy.next`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `MACDStrategy.log`

**Kind:** method · **Status:** stable · **Owner:** `simulation.backtest.cross_validation.strategies.macd_strategy`

**Purpose:** Print ``txt`` prefixed by the date when printing is enabled.

**Exact API:** {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.log` · **Source:** [simulation/backtest/cross_validation/strategies/macd_strategy.py:41](../../../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L41)

**Inputs and outputs:**

- **Args:**

  ```text
  txt: Message to print.
  dt: Date or datetime shown before the message; defaults to the current bar's date.
  doprint: Print even when the ``printlog`` parameter is false.
  ```

**Observed usage:**

1. [production caller: `notify_order`](../../../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L64)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
        if order.status in [order.Submitted, order.Accepted]:
            return

        if order.status in [order.Completed]:
            if order.isbuy():
                self.log(
                    f"BUY EXECUTED, Price: {order.executed.price:.2f}, "
                    f"Cost: {order.executed.value:.2f}, "
                    f"Comm: {order.executed.comm:.2f}"
                )
                self.buyprice = order.executed.price
                self.buycomm = order.executed.comm
            else:
                self.log(
                    f"SELL EXECUTED, Price: {order.executed.price:.2f}, "
# … caller assertions omitted …
```

2. [production caller: `notify_trade`](../../../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L92)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def notify_trade(self, trade) -> None:
    if not trade.isclosed:
        return

    self.log(f"OPERATION PROFIT, GROSS: {trade.pnl:.2f}, NET: {trade.pnlcomm:.2f}")
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `MACDStrategy.next`

**Kind:** method · **Status:** stable · **Owner:** `simulation.backtest.cross_validation.strategies.macd_strategy`

**Purpose:** Evaluate the current MACD signal and submit an order when eligible.

**Exact API:** {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.next` · **Source:** [simulation/backtest/cross_validation/strategies/macd_strategy.py:94](../../../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L94)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = MACDStrategy(...)
result = instance.next()
```

**Lifecycle context:** This callable participates in `MACDStrategy`: Backtrader implementation of the MACD baseline strategy. Related public lifecycle methods: {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.log`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.notify_order`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.notify_trade`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.next`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.stop`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `MACDStrategy.notify_order`

**Kind:** method · **Status:** stable · **Owner:** `simulation.backtest.cross_validation.strategies.macd_strategy`

**Purpose:** Update the pending-order marker and logged fills when the broker reports a status.

**Exact API:** {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.notify_order` · **Source:** [simulation/backtest/cross_validation/strategies/macd_strategy.py:53](../../../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L53)

**Inputs and outputs:**

- **Args:**

  ```text
  order: Backtrader order whose status changed; ``Submitted`` and ``Accepted`` are ignored.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = MACDStrategy(...)
result = instance.notify_order(order=...)
```

**Lifecycle context:** This callable participates in `MACDStrategy`: Backtrader implementation of the MACD baseline strategy. Related public lifecycle methods: {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.log`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.notify_order`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.notify_trade`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.next`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.stop`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `MACDStrategy.notify_trade`

**Kind:** method · **Status:** stable · **Owner:** `simulation.backtest.cross_validation.strategies.macd_strategy`

**Purpose:** Log gross and net profit when a trade closes.

**Exact API:** {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.notify_trade` · **Source:** [simulation/backtest/cross_validation/strategies/macd_strategy.py:83](../../../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L83)

**Inputs and outputs:**

- **Args:**

  ```text
  trade: Backtrader trade; ignored until ``isclosed`` is true.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = MACDStrategy(...)
result = instance.notify_trade(trade=...)
```

**Lifecycle context:** This callable participates in `MACDStrategy`: Backtrader implementation of the MACD baseline strategy. Related public lifecycle methods: {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.log`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.notify_order`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.notify_trade`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.next`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.stop`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `MACDStrategy.stop`

**Kind:** method · **Status:** stable · **Owner:** `simulation.backtest.cross_validation.strategies.macd_strategy`

**Purpose:** Report strategy state when the backtest finishes.

**Exact API:** {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.stop` · **Source:** [simulation/backtest/cross_validation/strategies/macd_strategy.py:112](../../../../simulation/backtest/cross_validation/strategies/macd_strategy.py#L112)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = MACDStrategy(...)
result = instance.stop()
```

**Lifecycle context:** This callable participates in `MACDStrategy`: Backtrader implementation of the MACD baseline strategy. Related public lifecycle methods: {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.log`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.notify_order`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.notify_trade`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.next`, {py:obj}`simulation.backtest.cross_validation.strategies.macd_strategy.MACDStrategy.stop`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`
