"""Offline API contract checks: no production DB, provider calls or scheduler."""
from unittest.mock import Mock
import ast
from pathlib import Path

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.auth import get_current_user_id
from api.routers import lookup, performance, trades


@pytest.mark.parametrize('route', ['trades', 'performance'])
def test_missing_quote_never_uses_another_ticker(monkeypatch, route):
    import yfinance
    frame = pd.DataFrame({('Close', 'AAA'): [110.0]})
    monkeypatch.setattr(yfinance, 'download', lambda *a, **kw: frame)
    trades._PRICE_CACHE.clear()
    rows = [dict(ticker=t, status='OPEN', entry_price=100, position_size=10)
            for t in ['AAA', 'MISSING']]
    enrich = trades._enrich_open_trades_inline if route == 'trades' else performance._enrich_open_trades
    result = enrich(rows)
    assert result[0]['current_price'] == 110
    assert result[0]['unrealized_pnl'] == 100
    assert 'current_price' not in result[1]
    assert 'unrealized_pnl' not in result[1]
    trades._PRICE_CACHE.clear()


def client_for(router, prefix):
    app = FastAPI()
    app.include_router(router, prefix=prefix)
    app.dependency_overrides[get_current_user_id] = lambda: 'test-owner'
    return TestClient(app)


def test_trades_and_performance_share_partial_marked_pnl(monkeypatch):
    import yfinance
    monkeypatch.setattr(yfinance, 'download', lambda *a, **kw:
                        pd.DataFrame({('Close', 'AAA'): [105.0]}))
    trades._PRICE_CACHE.clear()
    row = dict(id=1, ticker='AAA', status='OPEN', entry_price=100,
               position_size=100, partial_exit_price=110, partial_exit_pct=33,
               initial_stop=90, stop_loss=100, initial_risk=1000, r_multiple=None)
    storage = Mock()
    storage.get_all_trades.return_value = [row]
    storage.get_closed_trades.return_value = []
    monkeypatch.setattr(trades, 'get_paper_storage', lambda: storage)
    monkeypatch.setattr(performance, 'get_paper_storage', lambda: storage)
    a = client_for(trades.router, '/api/trades').get('/api/trades').json()['trades'][0]
    b = client_for(performance.router, '/api/performance').get('/api/performance').json()['open_trades'][0]
    for output in (a, b):
        assert output['unrealized_pnl'] == 665
        assert output['unrealized_pnl_pct'] == 6.65
        assert output['initial_stop'] == 90 and output['stop_loss'] == 100
        assert output['initial_risk'] == 1000 and output['r_multiple'] is None
    trades._PRICE_CACHE.clear()


def test_performance_reports_net_of_trading_cost(monkeypatch):
    """Paper fiyatları maliyetsiz; ekrandaki para maliyet sonrası olmalı (tek kaynak: ayar)."""
    from swing_trader.small_cap.settings_config import SmallCapSettings
    settings = SmallCapSettings().model_copy(update={'slippage_bps_per_side': 25})   # 0.50 gidiş-dönüş
    monkeypatch.setattr('swing_trader.small_cap.settings_config.load_settings', lambda *a, **k: settings)
    closed = [dict(id=1, ticker='WIN', status='TIMEOUT', entry_price=100, position_size=10,
                   realized_pnl=3.0, realized_pnl_pct=0.30, exit_date='2026-10-02'),
              dict(id=2, ticker='BIG', status='TARGET', entry_price=50, position_size=20,
                   realized_pnl=100.0, realized_pnl_pct=10.0, exit_date='2026-10-03'),
              dict(id=3, ticker='REJ', status='REJECTED', entry_price=10, position_size=1,
                   realized_pnl=0.0, realized_pnl_pct=0.0, exit_date='2026-10-04')]
    storage = Mock()
    storage.get_all_trades.return_value = closed
    storage.get_closed_trades.return_value = closed
    monkeypatch.setattr(performance, 'get_paper_storage', lambda: storage)
    body = client_for(performance.router, '/api/performance').get('/api/performance').json()
    s = body['summary']
    assert s['cost_round_trip_pct'] == 0.5 and s['commission_usd_per_side'] == 1.5   # Midas 1.5$/emir
    assert s['win_rate'] == 100.0 and s['total_pnl_pct'] == 10.3          # brüt değişmedi
    # her işlem 1.000$ → 2 emir × 1.5$ = %0.30 ek: (0.30−0.50−0.30) + (10.0−0.50−0.30)
    assert s['net_total_pnl_pct'] == pytest.approx(8.7)
    assert (s['net_wins'], s['net_losses'], s['net_win_rate']) == (1, 1, 50.0)
    assert s['net_total_pnl'] == pytest.approx(3.0 - 5.0 - 3.0 + 100.0 - 5.0 - 3.0)
    rows = {t['ticker']: t for t in body['recent_closed']}
    assert rows['WIN']['net_pnl_pct'] == pytest.approx(-0.5) and 'net_pnl' not in rows['REJ']


def test_execution_warning_survives_update_and_patch_contract(monkeypatch):
    row = dict(id=1, ticker='AAA', status='OPEN', execution_warning='REVIEW_REQUIRED: INTRADAY_ENTRY')
    tracker, storage = Mock(), Mock()
    tracker.update_all_open_trades.return_value = [row]
    tracker.update_trade_status.return_value = row
    storage.get_trade_by_id.return_value = row
    storage.update_trade.return_value = True
    monkeypatch.setattr(trades, 'get_paper_tracker', lambda: tracker)
    monkeypatch.setattr(trades, 'get_paper_storage', lambda: storage)
    client = client_for(trades.router, '/api/trades')
    refreshed = client.post('/api/trades/update-prices')
    edited = client.patch('/api/trades/1', json={'stop_loss': 101})
    assert refreshed.status_code == edited.status_code == 200
    assert refreshed.json()['trades'][0]['execution_warning'] == row['execution_warning']
    assert edited.json()['trade']['execution_warning'] == row['execution_warning']


def test_lookup_exposes_existing_risk_atr_without_recomputing(monkeypatch):
    engine = Mock()
    engine.filters.apply_all_filters.return_value = (True, {})
    engine.signals.describe_setup.return_value = {}
    engine.signals.check_all_triggers.return_value = (True, {})
    engine.signals.check_boosters.return_value = {'swing_ready': True}
    engine.scoring.calculate_quality_score.return_value = 81
    engine._classify_swing_type.return_value = ('A', (2, 15), 'test')
    engine.risk.add_risk_management.return_value = dict(
        stop_loss=90, target_1=110, target_2=120, atr=4.25, position_size=22)
    frame = pd.DataFrame({'High': [102], 'Low': [98], 'Close': [100]})
    result = lookup._analyze_smallcap_ticker('AAA', frame, {}, engine, 25000)
    assert result['atr'] == 4.25 and result['position_size'] == 22
    assert result['hold_days'] == (2, 15)
    assert engine.risk.add_risk_management.call_args.args[2] == 25000


def test_production_modules_do_not_import_discovery_research():
    root = Path(__file__).resolve().parents[1]
    for folder in ('api', 'swing_trader/small_cap', 'swing_trader/data', 'swing_trader/paper_trading'):
        for source in (root / folder).rglob('*.py'):
            if 'tests' in source.parts:
                continue
            tree = ast.parse(source.read_text(encoding='utf-8-sig'))
            for node in ast.walk(tree):
                names = [n.name for n in node.names] if isinstance(node, ast.Import) else (
                    [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
                assert not any('discovery' in name.split('.') for name in names), source


def test_performance_filters_by_strategy(monkeypatch):
    """H6S ana strateji ve eski kurallar (NULL dahil) ayrı hesaplar olarak raporlanır."""
    rows = [dict(id=1, ticker='NEW', status='TIMEOUT', strategy='H6S', entry_price=10, position_size=100,
                 realized_pnl=50.0, realized_pnl_pct=5.0, exit_date='2026-10-02'),
            dict(id=2, ticker='OLD', status='STOPPED', strategy=None, entry_price=10, position_size=100,
                 realized_pnl=-30.0, realized_pnl_pct=-3.0, exit_date='2026-10-03')]
    storage = Mock()
    storage.get_all_trades.return_value = rows
    storage.get_closed_trades.return_value = rows
    monkeypatch.setattr(performance, 'get_paper_storage', lambda: storage)
    c = client_for(performance.router, '/api/performance')
    assert c.get('/api/performance', params={'strategy': 'H6S'}).json()['summary']['closed_trades'] == 1
    legacy = c.get('/api/performance', params={'strategy': 'LEGACY'}).json()
    assert [t['ticker'] for t in legacy['recent_closed']] == ['OLD']
    assert c.get('/api/performance').json()['summary']['closed_trades'] == 2


@pytest.mark.parametrize('method,path', [('put', '/api/settings'), ('post', '/api/settings/reset'),
                                         ('post', '/api/genai/chat'), ('post', '/api/genai/train'),
                                         ('post', '/api/backtest/smallcap'), ('post', '/api/lookup')])
def test_write_and_costly_endpoints_require_login(monkeypatch, method, path):
    """2026-11-22: bu uçlar girişsiz çağrılabiliyordu (canlı ayarları değiştirme / LLM kredisi)."""
    import api.auth as auth
    from api.routers import settings as settings_router, genai, backtest, lookup
    monkeypatch.setattr(auth, 'SUPABASE_JWT_SECRET', 'configured')       # production: auth açık
    app = FastAPI()                                                          # api/main.py ile aynı önekler
    app.include_router(settings_router.router)
    app.include_router(genai.router, prefix='/api/genai')
    app.include_router(backtest.router, prefix='/api/backtest')
    app.include_router(lookup.router, prefix='/api/lookup')
    c = TestClient(app)
    assert getattr(c, method)(path, json={}).status_code == 401
    assert c.get('/api/settings').status_code == 200                       # okuma açık kalır


def test_admin_allowlist_blocks_other_accounts(monkeypatch):
    import api.auth as auth
    from api.routers import settings as settings_router
    monkeypatch.setattr(auth, 'ADMIN_EMAILS', {'owner@example.com'})
    app = FastAPI()
    app.include_router(settings_router.router)
    app.dependency_overrides[auth.verify_token] = lambda: {'sub': 'u2', 'email': 'stranger@example.com'}
    assert TestClient(app).put('/api/settings', json={}).status_code == 403


def test_midas_orders_buy_sell_hold():
    from datetime import date as _d
    from api.routers.orders import build_orders
    rows = [dict(id=1, ticker='NEW', status='PENDING', strategy='H6S', entry_date='2026-11-20 16:40',
                 signal_price=20.0, entry_price=20.0, position_size=50, atr=1.0),
            dict(id=2, ticker='EXIT', status='OPEN', strategy='H6S', entry_date='2026-11-13T14:30:00Z',
                 entry_price=30.0, position_size=33, stop_loss=27.0, atr=1.2),
            dict(id=3, ticker='KEEP', status='OPEN', strategy='H6S', entry_date='2026-11-20T14:30:00Z',
                 entry_price=10.0, position_size=100, stop_loss=9.0, atr=0.4),
            dict(id=4, ticker='OLD', status='OPEN', strategy=None, entry_date='2026-11-20T14:30:00Z',
                 entry_price=5.0, position_size=10, stop_loss=4.0),
            dict(id=5, ticker='TODAY', status='OPEN', strategy='H6S', entry_date='2026-11-12T14:30:00Z',
                 entry_price=40.0, position_size=25, stop_loss=36.0, atr=1.6)]
    o = build_orders(rows, _d(2026, 11, 23), 10000.0, strategy="H6S")                     # Pazartesi
    assert o['session'] == '2026-11-23'
    assert o['buy'] == [dict(ticker='NEW', shares=50, est_price=20.0, est_cost=1000.0, stop_distance=2.5,
                             est_stop=17.5, buy_day='2026-11-23', sell_day='2026-12-03', overdue=False, trade_id=1,
                             found_day='2026-11-20')]
    # 12 Kas girişi: 12,13,16,17,18,19,20,23 → 8. seans bugün → kapanışta SAT
    assert [(r['ticker'], r['sell_day']) for r in o['sell']] == [('TODAY', '2026-11-23')]
    # 13 Kas girişi → 8. seans 24 Kas (TUT); 20 Kas girişi → 2 Ara (TUT; 26 Kas Şükran Günü tatil)
    assert [(r['ticker'], r['sell_day']) for r in o['hold']] == [('EXIT', '2026-11-24'), ('KEEP', '2026-12-02')]
    assert 'OLD' not in {r['ticker'] for k in ('buy', 'sell', 'hold') for r in o[k]}
    assert o['held'] == 1000 + 990 + 1000 + 1000 and o['free'] == 10000 - 3990



def test_midas_orders_show_loss_streak_brake():
    from datetime import date as _d
    from api.routers.orders import build_orders
    losers = [dict(id=10 + i, ticker=f"L{i}", status="STOPPED", strategy="H6S", exit_date=f"2026-11-1{i}",
                   realized_pnl_pct=-2.0) for i in range(3)]
    assert build_orders(losers, _d(2026, 11, 23), 10000.0, strategy="H6S")["loss_streak_brake"] is True
    assert build_orders(losers[:2], _d(2026, 11, 23), 10000.0, strategy="H6S")["loss_streak_brake"] is False


def test_net_of_cost_includes_fixed_midas_fee():
    from swing_trader.paper_trading.costs import net_of_cost
    t = dict(entry_price=10.0, position_size=100, realized_pnl=20.0, realized_pnl_pct=2.0)
    assert net_of_cost(t, 0.20, 1.5) == (15.0, 1.5)                       # 20 − 2 spread − 2×1.5 ücret
    assert net_of_cost(dict(t, partial_exit_price=11.0), 0.20, 1.5) == (13.5, 1.35)   # kısmi satış = 3. emir
    assert net_of_cost(t, 0.20) == (18.0, 1.8)                            # ücretsiz çağrı eski sonuç


def test_account_equity_compounds_closed_net():
    from swing_trader.paper_trading.costs import account_equity
    rows = [dict(status="TIMEOUT", entry_price=10.0, position_size=100, realized_pnl=50.0, realized_pnl_pct=5.0),
            dict(status="STOPPED", entry_price=20.0, position_size=50, realized_pnl=-30.0, realized_pnl_pct=-3.0),
            dict(status="OPEN", entry_price=5.0, position_size=10, realized_pnl=None, realized_pnl_pct=None),
            dict(status="REJECTED", entry_price=5.0, position_size=10, realized_pnl=0.0, realized_pnl_pct=0.0)]
    # 10.000 + (50 − 2 − 3) + (−30 − 2 − 3) = 10.010
    assert account_equity(10_000, rows, 0.20, 1.5) == 10_010.0


def test_midas_orders_use_compounded_equity():
    from datetime import date as _d
    from api.routers.orders import build_orders
    rows = [dict(id=1, ticker="WIN", status="TIMEOUT", strategy="H6S", exit_date="2026-11-18",
                 entry_price=10.0, position_size=100, realized_pnl=500.0, realized_pnl_pct=50.0),
            dict(id=2, ticker="NEW", status="PENDING", strategy="H6S", entry_date="2026-11-20 16:40",
                 signal_price=20.0, entry_price=20.0, position_size=50, atr=1.0),
            dict(id=3, ticker="OLDW", status="TIMEOUT", strategy=None, exit_date="2026-11-18",
                 entry_price=10.0, position_size=100, realized_pnl=900.0, realized_pnl_pct=90.0)]
    o = build_orders(rows, _d(2026, 11, 23), 10000.0, 0.20, 1.5, strategy="H6S")
    assert o["start"] == 10000.0 and o["account"] == 10000 + 500 - 2 - 3      # LEGACY kârı H6S hesabına girmez
    assert o["free"] == 10495.0 - 1000.0 and o["idle_pct"] == round(100 * 9495 / 10495, 1)
    assert o["fee_per_order"] == 1.5


def test_midas_orders_grw_buy_sell_hold():
    """Ana kural GRW: AL (dip ve stop kuralıyla), SAT (kapanış 50 günlük ortalamanın altında → açılışta), TUT."""
    import json as _json
    from datetime import date as _d
    from api.routers.orders import build_orders
    rows = [dict(id=1, ticker='NEW', status='PENDING', strategy='GRW', entry_date='2026-11-20 16:40',
                 signal_price=50.0, entry_price=50.0, position_size=25, initial_stop=44.0, stop_loss=46.0),
            dict(id=2, ticker='OUT', status='OPEN', strategy='GRW', entry_date='2026-10-13T13:30:00Z',
                 entry_price=30.0, position_size=40, stop_loss=28.5,
                 execution_state=_json.dumps(dict(version=1, sell_next=True))),
            dict(id=3, ticker='KEEP', status='OPEN', strategy='GRW', entry_date='2026-11-10T14:30:00Z',
                 entry_price=20.0, position_size=60, stop_loss=18.4, execution_state=_json.dumps(dict(version=1))),
            dict(id=4, ticker='H6', status='OPEN', strategy='H6S', entry_date='2026-11-20T14:30:00Z',
                 entry_price=10.0, position_size=100, stop_loss=9.0, atr=0.4)]
    o = build_orders(rows, _d(2026, 11, 23), 10000.0)                     # varsayılan plan: GRW
    assert (o['strategy'], o['max_stop_pct'], o['risk_pct'], o['sma']) == ('GRW', 8.0, 1.0, 50)
    assert o['buy'] == [dict(ticker='NEW', shares=25, est_price=50.0, est_cost=1250.0, buy_day='2026-11-23',
                             overdue=False, trade_id=1, found_day='2026-11-20', signal_low=44.0, est_stop=46.0,
                             stop_distance=4.0, sell_day=None)]
    assert [(r['ticker'], r['sell_day']) for r in o['sell']] == [('OUT', '2026-11-23')]
    assert [(r['ticker'], r['sell_day'], r['stop']) for r in o['hold']] == [('KEEP', None, 18.4)]
    assert o['held'] == 1250 + 1200 + 1200 and o['free'] == 10000 - 3650  # H6S pozisyonu GRW hesabına girmez
    old = build_orders(rows, _d(2026, 11, 23), 10000.0, strategy="H6S")   # kapanana kadar ayrı blokta
    assert [r['ticker'] for r in old['hold']] == ['H6'] and old['hold_sessions'] == 8


def test_midas_orders_say_why_a_stock_was_found_and_how_a_position_stands():
    """AL satırı: hangi gün, neden bulundu (büyüme rakamları, 12 aylık getiri). TUT / SAT satırı: son fiyat,
    kâr/zarar, kaç seanstır elde, stopa ve satış çizgisine (50 günlük ortalama) uzaklık."""
    import json as _json
    from datetime import date as _d
    from api.routers.orders import build_orders
    state = dict(version=1, bars=9, sma=21.0, processed={"2026-11-19": "x", "2026-11-20": "y"})
    rows = [dict(id=1, ticker='NEW', status='PENDING', strategy='GRW', entry_date='2026-11-20 16:40',
                 signal_price=50.0, entry_price=50.0, position_size=25, initial_stop=44.0, stop_loss=46.0),
            dict(id=3, ticker='KEEP', status='OPEN', strategy='GRW', entry_date='2026-11-10T14:30:00Z',
                 entry_price=20.0, position_size=60, stop_loss=18.4, current_price=23.0,
                 execution_state=_json.dumps(state)),
            dict(id=5, ticker='BARE', status='OPEN', strategy='GRW', entry_date='2026-11-20T14:30:00Z',
                 entry_price=10.0, position_size=10, stop_loss=9.5),
            dict(id=6, ticker='JMP', status='PENDING', strategy='THR', entry_date='2026-11-20 16:40',
                 signal_price=30.0, entry_price=30.0, position_size=66, initial_stop=28.5, stop_loss=28.5)]
    growth = dict(known=True, ok=True, sales_growth_pct=41.5, quarter_end="2026-09-30")
    scans = {"2026-11-20": dict(asof="2026-11-20", tickers=[dict(ticker="NEW", ret_12m=1.5, growth=growth)],
                                wide=[dict(ticker="JMP", kind="THR", ret_12m=0.7, growth=growth)]),
             "2026-11-09": dict(asof="2026-11-09", tickers=[dict(ticker="KEEP", ret_12m=0.3)])}
    o = build_orders(rows, _d(2026, 11, 23), 10000.0, scans=scans)
    (buy,) = o["buy"]
    assert (buy["found_day"], buy["ret_12m"], buy["growth"]) == ("2026-11-20", 1.5, growth)
    keep, bare = (next(r for r in o["hold"] if r["ticker"] == t) for t in ("KEEP", "BARE"))
    assert (keep["last_price"], keep["pnl_pct"], keep["pnl_usd"], keep["sessions"]) == (23.0, 15.0, 180.0, 9)
    assert (keep["price_day"], keep["to_stop_pct"], keep["sma_level"], keep["to_sma_pct"]) == ("2026-11-20", 20.0, 21.0, 8.7)
    assert (keep["found_day"], keep["ret_12m"]) == ("2026-11-09", 0.3)               # alıştan önceki seans = sinyal günü
    assert "last_price" not in bare and "sessions" not in bare and bare["found_day"] == "2026-11-19"
    (jmp,) = build_orders(rows, _d(2026, 11, 23), 10000.0, strategy="THR", scans=scans)["buy"]
    assert (jmp["found_day"], jmp["ret_12m"]) == ("2026-11-20", 0.7)                 # sıçrama hesabı: wide listesinden
    assert "ret_12m" not in build_orders(rows, _d(2026, 11, 23), 10000.0)["buy"][0]  # günlük yoksa yalnız tarih


def test_midas_orders_grw_half_risk_after_two_losses():
    from datetime import date as _d
    from api.routers.orders import build_orders
    losers = [dict(id=10 + i, ticker=f"L{i}", status="STOPPED", strategy="GRW", exit_date=f"2026-11-1{i}",
                   realized_pnl_pct=-2.0) for i in range(2)]
    o = build_orders(losers, _d(2026, 11, 23), 10000.0)
    assert o["loss_streak_brake"] is True and o["risk_pct"] == 0.5
    assert build_orders(losers[:1], _d(2026, 11, 23), 10000.0)["risk_pct"] == 1.0


def test_midas_orders_thrust_account_is_separate_and_uses_the_main_rule_order_rules():
    """Ek AG: sıçrama hesabı (THR) kendi nakdi ve kendi freniyle; AL / SAT / TUT kuralları ana kuralla aynı."""
    import json as _json
    from datetime import date as _d
    from api.routers.orders import build_orders
    rows = [dict(id=1, ticker='JMP', status='PENDING', strategy='THR', entry_date='2026-11-20 16:40',
                 signal_price=30.0, entry_price=30.0, position_size=66, initial_stop=28.5, stop_loss=28.5),
            dict(id=2, ticker='OUT', status='OPEN', strategy='THR', entry_date='2026-10-13T13:30:00Z',
                 entry_price=30.0, position_size=10, stop_loss=28.5,
                 execution_state=_json.dumps(dict(version=1, sell_next=True))),
            dict(id=3, ticker='MAIN', status='OPEN', strategy='GRW', entry_date='2026-11-10T14:30:00Z',
                 entry_price=20.0, position_size=60, stop_loss=18.4, execution_state=_json.dumps(dict(version=1)))]
    t = build_orders(rows, _d(2026, 11, 23), 10000.0, strategy="THR")
    assert (t['strategy'], t['max_stop_pct'], t['risk_pct'], t['sma']) == ('THR', 8.0, 1.0, 50)
    assert [(b['ticker'], b['signal_low'], b['est_stop'], b['sell_day']) for b in t['buy']] == [('JMP', 28.5, 28.5, None)]
    assert [r['ticker'] for r in t['sell']] == ['OUT'] and t['hold'] == []
    assert t['held'] == 66 * 30.0 + 300 and t['free'] == 10000 - t['held']
    g = build_orders(rows, _d(2026, 11, 23), 10000.0)
    assert [r['ticker'] for r in g['hold']] == ['MAIN'] and g['buy'] == [] and g['held'] == 1200
