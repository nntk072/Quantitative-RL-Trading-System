# Use QRL Studio

[Hướng dẫn tiếng Việt](use-studio-vi.md)

QRL Studio brings the trading terminal, paper accounts, research drafts and
local workspace tools into one browser. This guide follows the interface from
opening a workspace through reviewing a paper trade and inspecting research
evidence. Availability depends on the data and operator records in the workspace.

## Open a workspace

1. Install the project environment for your host architecture using the
   [deployment runbook](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/main-native/deploy/studio/README.md).
2. From the repository root, run `bash scripts/start_studio.sh 127.0.0.1 8080`
   on Linux or `./scripts/start_studio.ps1 -BindHost 127.0.0.1 -Port 8080`
   in Windows PowerShell.
3. Open `http://127.0.0.1:8080/`. If authentication is enabled, enter the
   configured token in the browser prompt. Reloading requires entering it again.
4. For a remote host, follow the runbook's SSH tunnel instructions. Keep the
   listener on loopback unless the operator has configured the documented proxy.

If startup reports a missing bundle, restore the matching release or follow
the runbook's frontend build instructions. Rebuilding replaces the distribution
files. Preserve any local changes before doing so.

## Find your way around

The left rail opens the workspace views. Hover over an icon for its full name,
or expand the sidebar. Press **Ctrl+K** or **Cmd+K** to open Quick Jump and
search for a view by its full name, such as **Trading Statistics** or **Live Operations**. Use arrow keys and Enter to choose an item. Escape closes
the palette or the workspace tools drawer.

| View | What to check |
| --- | --- |
| Trade | Chart source, clock, account, order ticket, positions and journal |
| Stats | Paper trading statistics and recorded results |
| Audit | Governance and evidence status |
| Train | Resolve a configuration draft and inspect registered actions or runs |
| Compute | Resource information and job status |
| Data | Dataset and feature inspection |
| Files | Browse workspace files and permitted local notes |
| Live Ops | Operational and broker status where configured |
| Settings | Display preferences, accounts and risk rules |

The top bar shows the selected account and account metrics. Check the source
label on the chart before interpreting prices. Demo data is synthetic. Missing
or stale information needs its source checked before use.
Use **Privacy** to mask balances and profit or loss on screen. Settings
can export and import browser preferences as JSON.

## Select a market and review history

1. Open **Trade**. The chart restores the saved selection when available.
   On a new workspace it requests the Nasdaq-100 index from Yahoo.
2. Select a watchlist row to load its chart. Search by ticker or names such as
   US100, NQ, ES, GC, BTC, Euro, Nvidia or Apple. The source appears beside the
   symbol. US100 and US500 searches open the corresponding index references.
   Yahoo data can be delayed. Binance supplies the listed USDT crypto pairs.
3. Use **Go to date** to view bars ending on a UTC date, and **Latest** to
   return to the newest available data. Choose the bar count or timeframe to
   change the window. Yahoo limits intraday history by interval. Daily bars
   or an explicitly opened local file can cover older dates.
4. Open **Replay**, choose **Select bar** and click a candle, or move the
   slider. Use **Play**, **Step** and the speed selector to review the sequence.
   Closing replay returns a preview to the selected date or latest data.

A missing provider response is shown as unavailable. The watchlist displays
quotes only after the selected source returns a price. Additions are checked
before saving. Availability can change and a quote does not guarantee every
interval is available. Local files can be opened from **+ Panel** using
**Open local data**. The source label remains visible.

The DOM displays a bounded Binance spot depth snapshot for supported pairs.
It refreshes while the panel is open. Other sources currently have no depth
feed in Studio. Choose Limit or Stop above the ladder, then select a price
to prepare a ticket. Shift-click also prepares a stop order. Review the ticket
before submitting. Depth quantities
represent resting orders, not traded volume.

Click the symbol at the left of the chart toolbar to search by market and
source. Open the interval menu to choose supported intervals or edit the
favorites shown on the toolbar. Tick and range charts require a tick feed.
The date picker lets you select a year, month and day. Use the product icons
on the right to open panels and pin or unpin them in **Products**. A panel's
**⋯** menu places it on any edge or in a floating window. Drag the panel
header onto an edge to dock it. Use the window controls to minimize, maximize
or close a panel. Reopen a closed chart from the dock.

The left chart rail contains drawing tools. Use the star to pin tools to the
movable favorites bar. Open **Indicators** to search studies, add or remove
them, and mark favorites. Chart ranges and the date picker are below the
chart. Strategy Tester and Strategy Builder open from the same lower bar.

## Practice with a paper ticket

1. Select the account in the top bar and check the symbol. A configured
   account only supports instruments with configured costs. Use a demo
   account for supported market references when the configured account does
   not support the symbol. The chart offers **Switch to $100K demo account**
   when that account can use the selected reference.
2. Select a supported demo account. Studio connects the current chart to that
   account automatically. For Yahoo and Binance, Studio uses confirmed closed
   bars and updates them while the terminal is visible. The ticket labels the
   confirmed close and its bar time. Yahoo provides the bar opening time when
   a closing timestamp is unavailable. A stale connection
   blocks ticket submission. This is paper
   execution and does not connect an order to a broker.
3. Open **Order** in **Execution**, or select the chart's buy or sell button
   to open the ticket. Set entry, stop and target. Under **Position sizing**,
   choose quantity, risk percent, risk in USD or position value in USD.
   Quantity updates automatically when the inputs change and is rounded down
   to the account's supported increment.
4. After selecting buy or sell on the chart, drag the draft stop or target
   handle to adjust the ticket. The shaded areas show the projected gain and
   loss. Their USD labels use the selected quantity and paper contract value
   before costs. An arrow marks a level outside the visible price range.
   Each exit can be entered as a price, points, ticks or USD. Ticks are
   available when the instrument has a known tick size. The paper stop and
   target are linked as OCO. When one fills, the other is canceled. With
   automatic sizing, use price, points or ticks for the stop to avoid a
   circular dependency between quantity and dollar stop distance.
   Select **Cancel** to dismiss the draft without placing an order. Use the
   panel's **⋯** menu to dock Execution or float it.
   Review the ticket before submitting. Check **Trade Ledger & Journal** for
   the resulting position or order.

Paper futures references use the CME multipliers for
[NQ and ES](https://www.cmegroup.com/education/courses/introduction-to-equity-index-products/discover-equity-index-notional-value-and-price)
and [GC](https://www.cmegroup.com/markets/metals/precious/gold/specs).
Continuous futures and index references are not executable broker contracts.
Configured account risk limits and costs remain in force.
For futures references and Binance pairs with published tick metadata, order
prices must follow the instrument increment. Chart handles snap to that
increment. Binance paper entries and edits require available tick metadata.

## Build and test a strategy

1. Open **Strategy Tester** from the lower chart bar and choose **Edit strategy**
   to open Strategy Builder. Choose a preset or edit entry and exit rules
   and risk settings.
2. Select **Run in Strategy Tester** to see the result on the current chart
   window. In **Strategy Tester**, choose the custom draft or a built-in
   strategy and select **Run Backtest**. **Edit strategy** returns to the
   same draft.
3. Use **Alert** to create a price rule for the selected symbol. Market rules
   check confirmed bars while the terminal is visible. Check notifications
   for triggered rules and source availability.

These chart diagnostics do not establish the validity of a registered study.

## Prepare and inspect research

1. Use **Data** to inspect the available dataset and feature context. Check
   timestamp, source and split information before comparing values.
2. In **Strategy Builder**, review entry and exit rules and save a preset when
   appropriate. A preview or sanity comparison is not a validated study.
3. In **Train**, choose the registered empirical study and configuration,
   then select **Resolve draft**. Review the seed and fold matrix,
   checkpoint schedule and resource requirements. Resolving a draft does
   not launch work.
4. Registered actions require an independently prepared admission record.
   Preview and submission recheck the record and current inputs. If the
   action is unavailable, ask the operator to inspect the admission
   requirements in the [Studio contracts](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/main-native/qrl/studio/README.md).
5. Use **Refresh** in the runs view to inspect available runs. Select runs
   and use **Compare Selected** only after checking their identities and
   period roles. Review **Audit** for missing evidence or blocked gates.

Keep the locked reporting period out of model and threshold selection.
Higher-timeframe values become available after close, and fitted feature
state must come from training rows. See the [research guide](../research/README.md)
for the validity rules.

In **Audit → Preflight**, choose the goal to see its relevant checks,
observation times and suggested fixes. A diagnostic command can be copied
when available. This guide does not authorize a launch.
Before submitting a verified registered action, inspect its resource
minimums, steps per seed and output scope. Cost and duration remain
unavailable until verified rates and runtime measurements exist.
In **Operations**, a recorded running job may have an unverified worker
after a restart. Only a worker observed through the current Studio process
can supply the displayed live progress estimate.
When resource sampling is enabled, registered training observes the average
utilization of devices visible to `nvidia-smi`. This includes other workloads
on those devices. The value becomes unknown when the observation is unavailable
or stale. It does not measure the training process's GPU share.

## Resume a paper workspace

After restarting, Studio restores saved positions and pending orders.
Opening the saved market chart checks the source and processes newly available
confirmed bars before resuming paper trading. Switching to an account with
exposure also opens its saved chart. If the source cannot be verified, Studio
keeps the account state and shows the saved chart for inspection. Retry the
connection before continuing.

## Open a workspace when copy recovery is required

If Studio refuses to start because the copy ledger needs operator recovery,
preserve the database and all files in `logs/studio/paper`. An operator can
open the workspace for inspection with
`python -m qrl.studio --host 127.0.0.1 --port 8080 --allow-recovery-workspace`
from the repository root. This option locks paper mutations and permits an
emergency pause. The readiness endpoint returns 503 while recovery is required.
Restore the matching ledger and provisioning records through the offline
recovery procedure before restarting normally. Do not create a replacement
provisioning file by hand.

## Use local workspace tools

1. Select **Workspace tools**. In **Assistant**, search for a local reference
   and open the result to inspect its source. Responses can use explicitly
   attached references when a local model is configured.
2. In **Notebook**, enter a notebook name and select **Open notebook**.
   Add Markdown, query or chart cells. Select **Save cells** before using
   **Run saved cell**. Opening a notebook never runs cells.
3. In **Editor**, search for a supported source file and use **Copy to draft**.
   Edit the private draft, preview the diff and review the selected changes
   before explicitly applying them. **Undo owned revision** is available
   only while the recorded revision still matches.
4. In **Recovery**, review the instructions before backing up. Export browser
   settings from **Settings** separately. Stop all Studio instances before
   an offline backup and restore into a new workspace using the
   [deployment runbook](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/main-native/deploy/studio/README.md#offline-backup-and-recovery).

The task terminal runs only registered tests with an expiring approval.
It does not accept arbitrary shell commands. Concurrent draft edits can
produce a conflict. Preserve your draft and reload the current revision
before resolving the conflict.

## Display and accessibility

Use **Settings → Privacy & Display → Language** to choose English or Tiếng Việt.
The preference is saved in the browser and included in exported settings.
Changing it updates the workspace and chart controls without restarting Studio.
Instrument symbols, file names, user content and provider diagnostics retain
their original values. Use the same settings section to adjust the theme and display preferences.
Use Tab and Shift+Tab to move focus, Enter to activate focused controls,
and Escape to dismiss the workspace drawer. At high zoom or narrow widths,
expand the navigation rail as needed and scroll within the active panel.
Check the visible focus indicator before activating a control. Export
settings before importing a replacement set on another browser.

## Troubleshoot

| Symptom | Next check |
| --- | --- |
| Browser cannot connect | Verify the listener port and SSH tunnel using the deployment runbook. |
| Authentication prompt returns | Confirm the operator's token is current and the browser has not reloaded. |
| Chart or historical context is missing | Check the source label, selected period and matching data or run records. |
| An order is rejected | Read the rejection reason and inspect account risk limits and existing exposure. |
| A draft cannot run | Save the current notebook revision or resolve the conflicting draft first. |
| A research action is unavailable | Check the registered action and its admission evidence with the operator. |
| Recovery reports a lock | Stop the owning Studio process through its operator and preserve the original state. |

For the exact admission, paper-account and notebook contracts, see the
[Studio package guide](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/main-native/qrl/studio/README.md). For deployment, token
handling and backup commands, see the
[deployment runbook](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/main-native/deploy/studio/README.md).
