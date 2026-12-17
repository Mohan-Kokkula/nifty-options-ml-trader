"""
Golden Ratio Profile (GRP) scalping module.

Rebuilds the GRP indicator's levels and trend lines in Python and trades the
level-to-level scalp rules (Golden Support -> CPR longs, CPR / Golden
Resistance -> Support shorts, break-and-retest) on NIFTY weekly options via
the existing Kotak Neo client.

Modules:
    grp_indicator  pure pandas indicator maths (levels, Scalper-Trend, BOI, FVG)
    rules          bar-by-bar signal + position engine shared by backtest and live
    config         ScalpConfig loaded from SCALP_* environment variables
    backtest       replay the engine on a 1-minute CSV
    executor       paper / Kotak Neo order execution for NIFTY options
    run_scalp      live polling loop (paper by default)
"""
