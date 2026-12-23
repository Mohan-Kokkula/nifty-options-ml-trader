# GRP scalper — Golden Ratio Profile levels → NIFTY options

Python rebuild of the ☘️ GOLDEN 🪷 RATIO 🪷 PROFILE ☘️ indicator plus the
level-to-level scalp rules, wired to the existing Kotak Neo client.

```
TradingView 1-min GIFT Nifty (NSEIX:NIFTY1!)  ──►  grp_indicator.py  (levels, ribbon, BOI, FVG)
                                                    │
                                                    ▼
                                               rules.py  (GRPScalpEngine: signals + exits)
                                                    │ Events
                                                    ▼
                                               executor.py ──► KotakNeoClient (NIFTY weekly CE / PE)
```

## What the indicator rebuild computes

| Piece | Formula | Checked against TradingView |
|---|---|---|
| Hourly blocks | start at hh:15 over **all** GIFT bars, pre-open included | 9:15 levels come from 08:15–09:15 |
| Golden Resistance | `[haH, mid + 0.618·rg]` of the previous block as a Heikin-Ashi candle | exact (16 Dec 13:15, 17 Dec 09:15 & 10:15) |
| Golden Support | `[mid − 0.618·rg, haL]` | exact |
| Golden CPR | `mid` and `haL + 0.38·rg` (bullish) / `haH − 0.38·rg` (bearish) | matches the rebuild; **can differ from the original indicator by 15–30 pts on some hours** → `config/scalp_cpr_overrides.json` |
| Scalper-Trend ribbon | EMA13(ohlc4) ± 0.8·ATR(11), sticky | flips matched the original on 16 Dec |
| BOI | EMA13(ohlc4) ± 0.63·SMA(TR,5) | — |
| FVG | 3-candle gap ≥ 3 pts | — |

B1/B2 blocks and the breakout line are not used: the rebuild doesn't define
B2 or the breakout line yet, and the rules below don't need them.

## Rules (agreed 16–17 Dec 2026)

| Setup | Entry | Stop | T1 (book half) | Rest |
|---|---|---|---|---|
| LONG_SUPPORT | touch of Golden Support | support lower line − 20 | CPR low | reversal candle / ribbon red; if CPR breaks with green ribbon → hold to Resistance |
| SHORT_CPR | rally from below into CPR | CPR top + 20 | Golden Support top | reversal / ribbon green; if support breaks with red ribbon → next support |
| SHORT_RESIST | touch of Golden Resistance | resistance top + 20 | CPR high | reversal / ribbon |
| LONG_CPR_HOLD | price above CPR dips in, green close back above, ribbon green (half size) | CPR low − 20 | Golden Resistance | reversal / ribbon |
| BREAK_RETEST | zone breaks with the ribbon, retest from the other side rejected | zone's other edge + 20 | next level | reversal / ribbon |

* Only if **T1 ≥ 1.5 × risk** and risk ≤ 45 pts.
* Against the ribbon → **half size**; the rest is added when the ribbon turns your way (before T1).
* After T1 the stop moves to entry. Square-off 15:15.
* Max 6 trades/day, 3-bar cooldown after a stop, −120 pt daily cap. A setup may fire again in the same
  hour block after the cooldown (`SCALP_ONE_SIGNAL_PER_SETUP_PER_BLOCK=true` restores one per block).
* FVG and BOI are recorded on every trade; set `SCALP_REQUIRE_FVG=true` / `SCALP_REQUIRE_BOI=true` to make them filters.

Long signals buy an ITM weekly **CE** (ATM − 100), short signals buy an ITM
weekly **PE** (ATM + 100). The account never sells options. `SCALP_ITM_OFFSET=200`
gives the GRP webinar's strikes (ATM ∓ 200, premium usually 200–300).

### GRP sweep-and-reclaim (added 22 Dec 2026, off by default)

`SCALP_ENABLE_SWEEP=true`. The only GRP rule so far that made money after costs in
both halves of a Sep–Dec 2026 test (1-min GIFT, Pine backtest, 1.75 pts costs per
trade, rules fixed on Sep–Oct before looking at Nov–Dec).

| | |
|---|---|
| Long | a 1-min candle wicks ≥ 2 pts below the **bottom of Golden Support** (or below **CPR low** when the last 2 closes were above CPR) and closes back above it, with **buying pressure** |
| Short | mirror: above the **top of Golden Resistance**, or above **CPR high** coming from below, with **selling pressure** |
| Trend filter | longs only while the **60-bar regression slope** is up, shorts only while it is down (the webinar's "1-hour trend") |
| Stop | sweep wick ∓ 3, max risk 40 |
| Exit | whole position: once the next GRP level (≥ 10 pts away) has traded, exit on the first opposite pressure candle close; else stop or 15:15 |
| Limits | each level once per hour block; no RR / ribbon / FVG gates |

| Period | Trades | Win % | Pts/trade before costs |
|---|---|---|---|
| Sep–Oct (design) | 11 | 45 | +15.2 |
| Nov–Dec (check) | 14 | 50 | +16.1 |
| Without the trend filter | 67 | 33 | +6.4 |

About one trade every three days — far too few to trust yet. Paper-trade it
with the other setups switched off:

```
SCALP_ENABLE_SWEEP=true
SCALP_ENABLE_SUPPORT_LONG=false
SCALP_ENABLE_RESISTANCE_SHORT=false
SCALP_ENABLE_CPR_SHORT=false
SCALP_ENABLE_CPR_HOLD_LONG=false
SCALP_ENABLE_BREAK_RETEST=false
```

Tested and **rejected** (lost money after costs in at least one half): the
webinar's two-candle pattern (green→red sell / red→green buy at a GRP level, in
the trend direction, closing beyond the breakout identifier, stop at the
pattern, 20 or 30-pt target): Sep–Oct +2.5, Nov–Dec −2.7 pts/trade after costs.
Without the breakout-identifier condition it was ~0 even on Sep–Oct.

## DD Nifty (added 24 Dec 2026, paper only)

`scalp/dd_nifty.py` (rules) and `scalp/run_dd.py` (loop) run on 5-minute
**NSE:NIFTY** and share only the paper executor with the GRP scalper.

| Same closed candle | Call | Put (mirror of the published call rules) |
|---|---|---|
| SuperTrend (10, 3) | up | down |
| RSI (14) | > 70 | < 30 |
| Daily pivots | close > R1 | close < S1 |
| Bollinger (20, 2) | close > upper band | close < lower band |

Exit: the book's stop (set at entry, never trailed), else SuperTrend flip, else
15:15. Entry candles must close by 15:00. No entry on the candle that closed a trade.

Three books take the same signals, each with its own `logs/<book>_journal.csv`:

* `DD_STOP`: stop at the entry candle's low (call) / high (put)
* `DD_LINE`: call stop at the lowest of R1, the entry candle's low and the previous
  candle's low; put stop at the highest of S1 and the two highs
* `DD_NOSTOP`: no stop

Books can re-enter at different times after a stop. `premium` is the Kotak
quote (0 = no quote, P&L is then a delta estimate and says so). There is no live switch.

Pine backtest, index points before costs, no option decay or spread, 2021 to 22 Dec 2026:

| Book | Trades | Pts/trade | Total | Win % | Avg loss |
|---|---|---|---|---|---|
| DD_NOSTOP | 1,029 | +11.6 | 11,926 | 47 | -55 |
| DD_STOP | 1,208 | +9.7 | 11,662 | 32 | -27 |
| DD_LINE | 1,062 | +11.3 | 12,000 | 44 | -47 |

Trailing the previous one or two candles' low was tested and rejected (total 4,062 and 4,553).

`tests/test_dd_nifty.py` checks the Python trades against TradingView for December 2026.

```powershell
.\run_dd.ps1                                            # paper day
uv run python -m scalp.run_dd --once                    # check data and login
uv run python -m scalp.dd_nifty --csv data\nifty_5m.csv # replay a CSV
```

## Run

```powershell
# 1. settings: copy what you need from config\scalp_settings.example into config\settings.env
# 2. tests
uv run pytest tests/test_scalp_grp.py -q
# 3. backtest (TradingView export of NSEIX:NIFTY1! 1m, IST, pre-open included)
uv run python -m scalp.backtest --csv data\gift_nifty_1m.csv --from 2026-12-01 --out reports\scalp
uv run python -m scalp.backtest --fetch --bars 5000           # or fetch via TV_USERNAME/TV_PASSWORD
# 4. paper trading (default) -- signals, Telegram alerts, logs\scalp_journal.csv
.\run_scalp.ps1
# 5. live -- needs DRY_RUN=false in settings.env AND -Live
.\run_scalp.ps1 -Live
```

## Safety

* Paper by default; live needs `DRY_RUN=false` **and** `--live`.
* Orders go through `KotakNeoClient.place_order` (WithdrawalGuard + RateLimiter).
* Live entries are gated by `RiskManager.can_open_trade()` (own state file `data/scalp_risk_state.json`).
* `BrokerCallTimeout` halts new entries and alerts — the order state is unknown, check Kotak Neo.
* Failed exits are retried every loop; after 3 failures the scalper halts and tells you to close manually.
* Entries are suppressed when the newest bar is older than `SCALP_MAX_DATA_LAG_SEC`.
* On start it replays today's bars silently to rebuild block memory, never trading history.
* Exchange SL is off by default (`SCALP_USE_EXCHANGE_SL`); MIS auto square-off is the last backstop if the PC dies.

## Known limits

* The 17 Dec morning replay: 4 trades, +46.7 pts per full size; both losers were
  counter-ribbon ("early") entries. One morning proves nothing — run the backtest
  over a month and paper-trade before going live.
* **CPR here is wrong for the current chart settings (found 23 Dec, not fixed yet).** The chart
  draws CPR from the previous 30 minutes (raw high/low, mid and 0.38/0.62 of the range), not from
  the hourly Heikin-Ashi candle. B1 is the 1/12 row of the previous hour with the largest
  |up - down| volume; B2 is the low/mid or mid/high VWAP band of the previous two hours.
* Backtest fills `zone_touch` entries AT the zone with no slippage. Live/paper orders go out
  after the signal bar closes, so the loop re-prices the entry at the current price and skips
  it if RR < `SCALP_LIVE_MIN_RR` (1.2) or the price has already used half the planned risk.
  Walking the 17 Dec morning through the loop every 10 s: the 09:20 support long was skipped
  (price had left the zone), the 09:24 CPR short filled at 25,595.5 (+Rs ~3.5k est.), the 10:16
  short was skipped (fill 8 pts from the stop) and the 10:41 resistance short lost (~Rs 1.1k).
  Expect live results below the backtest.
* Rupees are delta estimates unless Kotak option quotes are available.
