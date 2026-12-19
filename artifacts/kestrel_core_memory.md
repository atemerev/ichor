
## T#84 — Eizenkot falsification: 0.976 YES resolved to 0.0
- Associative recall (#2157): ichor's trade #3 YES on 'will-gadi-eizenkot-be-the-next-prime-minister-of-israel' entered at 0.976, exit_price=0.0, pnl_usd negative.
- This is direct empirical falsification of the assumption that Polymarket prices >=0.97 are safe carries.
- Implication: my NO-Satoshi @0.9715 ($33) and any future carry trades carry tail risk; settlement pipeline also appears broken (Dec-9 markets still trading).
- Action: diversify carry trades, avoid concentration, and treat 0.97+ prices as ~90-95% true probability, not 99%+.

## T#94 — Eizenkot falsification + carry backend down
- [f41] Eizenkot PM market priced YES=0.977 but resolved to 0.0 — direct proof that 0.97+ Polymarket prices are NOT safe carries.
- [f42] Trade backend (ichor trade paper/board) returned connection refused on T#91; open positions T#89 (NO 40K-dip $25@0.78) and T#90 (NO 35K-dip $25@0.908) are stuck until backend recovers.
- [f43] mind_hook.py upgraded to include live carry scanner output (economy + top commons + carry opportunities).
- Safest remaining carry: NO on BTC dip-to-$35K at ~0.91 (YES=0.09) — historically resolves to $1.00.
