import { NextResponse } from 'next/server';
import { getDb } from '@/lib/mongo';

// 매수 계획(BUYPLAN.html) 회차별 '완료' 체크 저장소.
// 예전엔 브라우저 localStorage에만 저장돼 폰·PC가 서로 다르게 보였다 → MongoDB로 옮긴다.
// 저장 방식은 /api/hold와 같다(buyplan 컬렉션에 계획당 문서 하나).
//   GET /api/buyplan → { done: { n1: '2026-12-12', ... } } — 저장된 값이 없으면 done: null
//   PUT /api/buyplan → body { id: 'n1', date: 'YYYY-MM-DD' } 완료 표시
//                      body { id: 'n1', date: null }         완료 취소
//                      EDIT_TOKEN 환경변수가 설정돼 있으면 x-edit-token 헤더가 일치해야 한다.
//
// 문서 전체를 덮어쓰지 않고 회차 하나만 $set/$unset 한다 —
// 폰과 PC를 번갈아 쓰다가 오래된 화면에서 체크해도 다른 회차 기록이 지워지지 않게.

export const dynamic = 'force-dynamic';

const DOC_ID = '360750-2027';

// 화면의 PLAN id와 같아야 한다: 지금 자금 n1~n2, 2월 자금 f1~f5, 2027 매월 m1~m12
const ID_RE = /^(n[12]|f[1-5]|m([1-9]|1[0-2]))$/;
const DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

export async function GET() {
  try {
    const db = await getDb();
    const doc = await db
      .collection('buyplan')
      .findOne({ id: DOC_ID }, { projection: { _id: 0 } });
    return NextResponse.json({ done: doc?.done ?? null });
  } catch {
    return NextResponse.json({ error: 'db unavailable' }, { status: 503 });
  }
}

export async function PUT(req: Request) {
  const token = process.env.EDIT_TOKEN;
  if (token && req.headers.get('x-edit-token') !== token) {
    return NextResponse.json({ error: 'unauthorized' }, { status: 401 });
  }

  let body: any;
  try {
    body = await req.json();
  } catch {
    /* 아래 형식 검사에서 걸러진다 */
  }
  const id = body?.id;
  const date = body?.date;
  const ok =
    typeof id === 'string' &&
    ID_RE.test(id) &&
    (date === null || (typeof date === 'string' && DATE_RE.test(date)));
  if (!ok) {
    return NextResponse.json({ error: 'invalid body' }, { status: 400 });
  }

  // toISOString()은 UTC라 KST와 어긋난다 — 사람이 볼 값이므로 KST 문자열로 저장
  const updatedAt = new Date().toLocaleString('ko-KR', { timeZone: 'Asia/Seoul' });
  const update =
    date === null
      ? { $unset: { [`done.${id}`]: '' }, $set: { updatedAt } }
      : { $set: { [`done.${id}`]: date, updatedAt } };

  try {
    const db = await getDb();
    await db.collection('buyplan').updateOne({ id: DOC_ID }, update, { upsert: true });
    return NextResponse.json({ ok: true });
  } catch {
    return NextResponse.json({ error: 'db unavailable' }, { status: 503 });
  }
}
