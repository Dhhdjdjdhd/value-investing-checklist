'use client';

import { useEffect, useState } from 'react';
import Link from 'next/link';
import type { StockMeta } from '@/lib/content';

// 분석 보고서 HTML은 <style>·<script>를 자체 포함한 완결 문서다.
// body만 뽑아 넣으면 스타일이 깨지므로 iframe으로 통째로 띄운다.

// 분석 보고서가 아닌 고정 탭 — 적립식 ETF 모니터링 화면
const MONITOR = { ticker: 'SNP500', name: 'S&P500', desc: '360750 · 모니터링' };

// 비밀번호로 잠긴 고정 탭 — LTP(Long-Term Plan). 티커처럼 보이게 위장 (RETIRE.html 자체에도 동일 게이트가 있어 직접 URL 접근도 막는다)
const RETIRE = { ticker: 'RETIRE', name: 'LTP', desc: '🔒 LTP-1 · LTP-2' };
const RETIRE_PW = '880115';
const RETIRE_KEY = 'vic-retire-ok';

// LTP 파생안 — 배당+나스닥 50:50 은퇴 플랜 (LTP와 같은 비밀번호·세션 키 공유)
const DIVNDQ = { ticker: 'DIVNDQ', name: 'LTP-2', desc: '🔒 배당+나스닥 50:50' };

// LTP 메뉴 하나 안에서 탭으로 전환 (2026-12-06 합침)
const LTP_TABS = [
  { ticker: RETIRE.ticker, label: 'LTP-1 · Long-term' },
  { ticker: DIVNDQ.ticker, label: 'LTP-2 · 배당+나스닥 50:50' },
];

// 매매 계좌 실시간 대시보드 — 분석 보고서가 아닌 고정 탭
const PORTFOLIO = { ticker: 'PORTFOLIO', name: '포트폴리오', desc: '보유·손익 실시간' };

// 미국 테크 내재가치표 — 시총 상위 기술주의 내재가치·목표 매수가
const USTECH = { ticker: 'USTECH', name: '미국 테크 표', desc: '내재가치·목표 매수가' };

// 한국 내재가치표 — 삼성전자·SK하이닉스 + ROIC 해자 후보 (2026-12-08)
const KRTECH = { ticker: 'KRTECH', name: '한국 표', desc: '삼전·닉스·해자 후보' };

// 목표가 감시 12 — 드로다운 모니터에 목표 매수가 알림을 건 해자 3종 이상 12개 (2026-11-15)
const TARGET12 = { ticker: 'TARGET12', name: '목표가 감시', desc: '모니터 알림 종목' };

// 미국 30년 국채 금리 — 국채 20% 분할매수 알림선(5.20·5.67·5.75·6.00%)과 함께 보는 차트 (2026-11-18)
const TYX = { ticker: 'TYX', name: '30년 국채 금리', desc: '^TYX · 분할매수 알림선' };

// S&P500 선물 차트 — 트레이딩뷰 위젯(ES1!), 360750 가격의 기준 (2026-11-27)
const ESF = { ticker: 'ESF', name: 'S&P 선물', desc: '24시간 S&P · 트레이딩뷰' };

// 360750 고점 대비 하락폭 차트 + 분할 매수 가격선 (2026-11-29)
const DD360 = { ticker: 'DD360', name: '360750 하락폭', desc: '고점 대비 · 매수 가격선' };

// 133690(TIGER 미국나스닥100) 고점 대비 하락폭 — DD360과 같은 화면, 비교 차트는 나스닥100 지수 (2026-12-16)
const DD133 = { ticker: 'DD133', name: '133690 하락폭', desc: '나스닥100 · 고점 대비' };

// 360750 남은 실탄 매수 계획 — 회차·날짜·앞당김 가격선 (2026-12-11)
const BUYPLAN = { ticker: 'BUYPLAN', name: '매수 계획', desc: '360750 · 2027 진입 일정' };

// 데스크톱 사이드바 숨김 상태 저장 키 — 새로고침 후에도 유지
const SIDEBAR_KEY = 'vic-sidebar-hidden';

export default function ReportTabs({ stocks }: { stocks: StockMeta[] }) {
  const [active, setActive] = useState(PORTFOLIO.ticker);
  // 모바일 햄버거 메뉴 열림 여부 — 데스크톱에서는 버튼이 숨겨져 항상 false
  const [menuOpen, setMenuOpen] = useState(false);
  // 데스크톱 사이드바 숨김 여부 — 모바일에서는 CSS가 별도 제어하므로 영향 없음
  const [collapsed, setCollapsed] = useState(false);

  // 저장된 숨김 상태 복원 (SSR 불일치 방지를 위해 마운트 후 읽는다)
  useEffect(() => {
    try {
      if (localStorage.getItem(SIDEBAR_KEY) === '1') setCollapsed(true);
    } catch {}
  }, []);

  const toggleSidebar = () => {
    setCollapsed((v) => {
      const next = !v;
      try {
        localStorage.setItem(SIDEBAR_KEY, next ? '1' : '0');
      } catch {}
      return next;
    });
  };

  // 탭 선택 공통 — 모바일 메뉴가 열려 있었다면 닫는다
  const select = (ticker: string) => {
    setActive(ticker);
    setMenuOpen(false);
  };

  // LTP 계열 잠금 탭 공통 — 한 번 인증하면 세션 동안 모두 열린다
  const openLocked = (ticker: string) => {
    if (sessionStorage.getItem(RETIRE_KEY) === '1') {
      select(ticker);
      return;
    }
    const input = window.prompt('비밀번호를 입력하세요');
    if (input === RETIRE_PW) {
      sessionStorage.setItem(RETIRE_KEY, '1');
      select(ticker);
    } else if (input !== null) {
      alert('비밀번호가 틀렸습니다');
    }
  };

  return (
    <div className="flex h-full">
      {/* vic-menu-btn: 사이드바가 숨겨지는 모바일에서만 노출되는 햄버거 버튼 (globals.css에서 제어) */}
      <button
        onClick={() => setMenuOpen(true)}
        aria-label="메뉴 열기"
        className="vic-menu-btn hidden fixed left-3 top-3 z-50 h-10 w-10 items-center justify-center rounded-full bg-navy text-[16px] text-white shadow-soft"
      >
        ☰
      </button>

      {/* vic-backdrop: 모바일 메뉴가 열렸을 때 바깥 터치로 닫는 딤 영역 */}
      {menuOpen && (
        <div
          onClick={() => setMenuOpen(false)}
          className="vic-backdrop hidden fixed inset-0 z-40 bg-black/35"
        />
      )}

      {/* vic-expand-btn: 데스크톱에서 사이드바를 숨겼을 때만 노출되는 펼침 버튼 (모바일은 globals.css가 감춤) */}
      {collapsed && (
        <button
          onClick={toggleSidebar}
          aria-label="메뉴 보이기"
          title="메뉴 보이기"
          className="vic-expand-btn fixed left-3 top-3 z-30 flex h-9 w-9 items-center justify-center rounded-full bg-navy text-[15px] text-white shadow-soft opacity-60 transition-opacity hover:opacity-100"
        >
          ☰
        </button>
      )}

      {/* vic-sidebar: 모바일(html.vic-mobile)에서는 globals.css가 숨기고, vic-open일 때 오버레이로 띄운다.
          데스크톱에서는 collapsed일 때 hidden (모바일 vic-open 규칙이 더 구체적이라 모바일 메뉴는 영향 없음) */}
      <aside
        className={`vic-sidebar ${menuOpen ? 'vic-open' : ''} ${collapsed ? 'hidden' : 'flex'} w-48 shrink-0 flex-col border-r border-line bg-white`}
      >
        <nav className="flex-1 overflow-y-auto p-2">
          <button
            onClick={() => select(MONITOR.ticker)}
            className={`mb-0.5 block w-full rounded px-3 py-2.5 text-left transition-colors ${
              active === MONITOR.ticker
                ? 'bg-navy text-white'
                : 'text-ink-2 hover:bg-paper-2 hover:text-navy'
            }`}
          >
            <span className="block text-[14px] font-bold">{MONITOR.name}</span>
            <span
              className={`block text-[11px] ${
                active === MONITOR.ticker ? 'text-white/70' : 'text-muted'
              }`}
            >
              {MONITOR.desc}
            </span>
          </button>

          <button
            onClick={() => select(ESF.ticker)}
            className={`mb-0.5 block w-full rounded px-3 py-2.5 text-left transition-colors ${
              active === ESF.ticker
                ? 'bg-navy text-white'
                : 'text-ink-2 hover:bg-paper-2 hover:text-navy'
            }`}
          >
            <span className="block text-[14px] font-bold">{ESF.name}</span>
            <span
              className={`block text-[11px] ${
                active === ESF.ticker ? 'text-white/70' : 'text-muted'
              }`}
            >
              {ESF.desc}
            </span>
          </button>

          <button
            onClick={() => select(DD360.ticker)}
            className={`mb-0.5 block w-full rounded px-3 py-2.5 text-left transition-colors ${
              active === DD360.ticker
                ? 'bg-navy text-white'
                : 'text-ink-2 hover:bg-paper-2 hover:text-navy'
            }`}
          >
            <span className="block text-[14px] font-bold">{DD360.name}</span>
            <span
              className={`block text-[11px] ${
                active === DD360.ticker ? 'text-white/70' : 'text-muted'
              }`}
            >
              {DD360.desc}
            </span>
          </button>

          <button
            onClick={() => select(DD133.ticker)}
            className={`mb-0.5 block w-full rounded px-3 py-2.5 text-left transition-colors ${
              active === DD133.ticker
                ? 'bg-navy text-white'
                : 'text-ink-2 hover:bg-paper-2 hover:text-navy'
            }`}
          >
            <span className="block text-[14px] font-bold">{DD133.name}</span>
            <span
              className={`block text-[11px] ${
                active === DD133.ticker ? 'text-white/70' : 'text-muted'
              }`}
            >
              {DD133.desc}
            </span>
          </button>

          <button
            onClick={() => select(BUYPLAN.ticker)}
            className={`mb-0.5 block w-full rounded px-3 py-2.5 text-left transition-colors ${
              active === BUYPLAN.ticker
                ? 'bg-navy text-white'
                : 'text-ink-2 hover:bg-paper-2 hover:text-navy'
            }`}
          >
            <span className="block text-[14px] font-bold">{BUYPLAN.name}</span>
            <span
              className={`block text-[11px] ${
                active === BUYPLAN.ticker ? 'text-white/70' : 'text-muted'
              }`}
            >
              {BUYPLAN.desc}
            </span>
          </button>

          <button
            onClick={() => openLocked(RETIRE.ticker)}
            className={`mb-0.5 block w-full rounded px-3 py-2.5 text-left transition-colors ${
              LTP_TABS.some((x) => x.ticker === active)
                ? 'bg-navy text-white'
                : 'text-ink-2 hover:bg-paper-2 hover:text-navy'
            }`}
          >
            <span className="block text-[14px] font-bold">{RETIRE.name}</span>
            <span
              className={`block text-[11px] ${
                LTP_TABS.some((x) => x.ticker === active) ? 'text-white/70' : 'text-muted'
              }`}
            >
              {RETIRE.desc}
            </span>
          </button>

          <button
            onClick={() => select(PORTFOLIO.ticker)}
            className={`mb-0.5 block w-full rounded px-3 py-2.5 text-left transition-colors ${
              active === PORTFOLIO.ticker
                ? 'bg-navy text-white'
                : 'text-ink-2 hover:bg-paper-2 hover:text-navy'
            }`}
          >
            <span className="block text-[14px] font-bold">{PORTFOLIO.name}</span>
            <span
              className={`block text-[11px] ${
                active === PORTFOLIO.ticker ? 'text-white/70' : 'text-muted'
              }`}
            >
              {PORTFOLIO.desc}
            </span>
          </button>

          <div className="my-2 border-t border-line" />

          <button
            onClick={() => select(USTECH.ticker)}
            className={`mb-0.5 block w-full rounded px-3 py-2.5 text-left transition-colors ${
              active === USTECH.ticker
                ? 'bg-navy text-white'
                : 'text-ink-2 hover:bg-paper-2 hover:text-navy'
            }`}
          >
            <span className="block text-[14px] font-bold">{USTECH.name}</span>
            <span
              className={`block text-[11px] ${
                active === USTECH.ticker ? 'text-white/70' : 'text-muted'
              }`}
            >
              {USTECH.desc}
            </span>
          </button>

          <button
            onClick={() => select(KRTECH.ticker)}
            className={`mb-0.5 block w-full rounded px-3 py-2.5 text-left transition-colors ${
              active === KRTECH.ticker
                ? 'bg-navy text-white'
                : 'text-ink-2 hover:bg-paper-2 hover:text-navy'
            }`}
          >
            <span className="block text-[14px] font-bold">{KRTECH.name}</span>
            <span
              className={`block text-[11px] ${
                active === KRTECH.ticker ? 'text-white/70' : 'text-muted'
              }`}
            >
              {KRTECH.desc}
            </span>
          </button>

          <button
            onClick={() => select(TARGET12.ticker)}
            className={`mb-0.5 block w-full rounded px-3 py-2.5 text-left transition-colors ${
              active === TARGET12.ticker
                ? 'bg-navy text-white'
                : 'text-ink-2 hover:bg-paper-2 hover:text-navy'
            }`}
          >
            <span className="block text-[14px] font-bold">{TARGET12.name}</span>
            <span
              className={`block text-[11px] ${
                active === TARGET12.ticker ? 'text-white/70' : 'text-muted'
              }`}
            >
              {TARGET12.desc}
            </span>
          </button>

          <button
            onClick={() => select(TYX.ticker)}
            className={`mb-0.5 block w-full rounded px-3 py-2.5 text-left transition-colors ${
              active === TYX.ticker
                ? 'bg-navy text-white'
                : 'text-ink-2 hover:bg-paper-2 hover:text-navy'
            }`}
          >
            <span className="block text-[14px] font-bold">{TYX.name}</span>
            <span
              className={`block text-[11px] ${
                active === TYX.ticker ? 'text-white/70' : 'text-muted'
              }`}
            >
              {TYX.desc}
            </span>
          </button>
        </nav>

        <div className="space-y-2 border-t border-line p-3">
          {/* 지금 보는 탭이 분석 종목일 때만 노출 — 화면의 HTML 보고서는 시각 자료이고,
              판정의 원본은 02.종목분석/*.md 체크리스트다. 원본으로 가는 유일한 통로. */}
          {stocks.some((s) => s.ticker === active) && (
            <Link
              href={`/stocks/${active}`}
              className="block text-[12px] font-bold text-navy hover:underline"
            >
              체크리스트 원문 →
            </Link>
          )}
          <div className="flex items-center justify-between">
            <Link
              href="/"
              className="text-[12px] text-muted hover:text-navy hover:underline"
            >
              ← 홈
            </Link>
            {/* vic-collapse-btn: 데스크톱 전용 숨기기 버튼 (모바일은 globals.css가 감춤) */}
            <button
              onClick={toggleSidebar}
              title="메뉴 숨기기"
              className="vic-collapse-btn text-[12px] text-muted hover:text-navy hover:underline"
            >
              메뉴 숨기기 ◀
            </button>
          </div>
        </div>
      </aside>

      <div className="flex h-full min-w-0 flex-1 flex-col">
        {/* LTP 계열일 때만 위에 탭 줄 — 잠금은 메뉴에서 이미 통과했다 */}
        {LTP_TABS.some((x) => x.ticker === active) && (
          <div className="flex shrink-0 gap-1 border-b border-line bg-white px-3 pt-2">
            {LTP_TABS.map((x) => (
              <button
                key={x.ticker}
                onClick={() => setActive(x.ticker)}
                className={`rounded-t px-3 py-1.5 text-[13px] font-bold transition-colors ${
                  active === x.ticker
                    ? 'bg-navy text-white'
                    : 'text-ink-2 hover:bg-paper-2 hover:text-navy'
                }`}
              >
                {x.label}
              </button>
            ))}
          </div>
        )}
        {/* key를 주어 탭 전환 시 iframe이 새로 마운트되도록 한다(스크롤 위치 초기화) */}
        <iframe
          key={active}
          src={`/reports/${active}.html`}
          title={`${active} 분석 보고서`}
          className="w-full flex-1 border-0"
        />
      </div>

      {/* vic-home-fab: 사이드바가 숨겨지는 모바일에서만 노출되는 홈 버튼 (globals.css에서 제어) */}
      <Link
        href="/"
        aria-label="홈으로"
        className="vic-home-fab hidden fixed bottom-5 right-5 z-50 h-12 w-12 items-center justify-center rounded-full bg-navy text-[18px] text-white shadow-soft"
      >
        ←
      </Link>
    </div>
  );
}
