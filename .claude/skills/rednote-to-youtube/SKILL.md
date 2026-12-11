---
name: rednote-to-youtube
description: rednote(小红书)에서 좋아요 많은 웃긴 영상을 찾아 다운로드하고, YouTube '꿀잼 창고' 채널에 중국어 제목·설명으로 비공개 업로드한 뒤 로컬 원본을 삭제한다. "영상 찾아서 올려줘", "rednote 영상 받아서 유튜브에" 같은 요청에 사용.
---

# rednote → YouTube 비공개 업로드

인자(`$ARGUMENTS`)가 있으면 rednote 검색어로 쓴다(예: `猫咪搞笑`). 없으면 `沙雕`로 검색한다.

## 원칙
- **업로드는 항상 비공개.** 남의 영상을 허락 없이 공개로 올리거나 게시 버튼을 누르지 않는다. 원작자 허락을 받았다고 사용자가 밝히면 그때만 공개 전환을 돕는다.
- **YouTube 제목·설명·해시태그는 전부 중국어(간체)로 쓴다.** 영상이 중국어이므로 한국어를 섞지 않는다. (사용자에게 하는 보고는 한국어)
- 후보 선정은 **Claude가 판단해 바로 진행**한다(사용자 확인 불필요). 기본 3개, 사용자가 개수를 말하면 그 수만큼.
- 로컬 원본은 **Studio 목록에 영상 길이가 잡힌 것(업로드 완료)을 확인한 뒤에만** 삭제한다.
- 저장 폴더: 프로젝트 루트의 `rednote_videos/` (없으면 생성).

## 중국어 제목·설명 작성법
- **제목**: 원제를 살리되 궁금증을 키우는 한 줄 + 이모지 1~2개. 100자 이내.
  - 원제 `给妈妈助眠` → `给妈妈助眠，结果先把自己笑死了 😴😂`
  - 원제 `《做局》` → `一人分饰多角《做局》🎭 精神状态belike`
  - 원제 `忙碌了一晚的咪师傅一个香吻都没有得到…` → `忙了一整晚的咪师傅，一个香吻都没得到… 😿`
- **설명**: 2줄 + 빈 줄 + 해시태그 3~4개.
  ```
  哄妈妈睡觉计划…能成功吗？🌙
  结局笑喷预警 🤣

  #妈妈 #助眠 #沙雕 #搞笑
  ```
- 해시태그는 내용 태그 2~3개 + `#搞笑`. 자주 쓰는 것: `#沙雕 #搞笑 #爆笑 #萌宠 #猫咪 #家庭 #校园 #挑战 #怀旧游戏`
- 원작자 이름·rednote 링크는 넣지 않는다(사용자 결정). 공개 전환 시에는 출처 표기를 권한다.

## 절차

### 0. 남은 파일 먼저
`rednote_videos/`에 지난번에 못 올린 mp4가 있으면(일일 한도 등) **새로 찾기 전에 그것부터 4단계로 올린다.** 원제는 파일명으로만 알 수 있으므로 파일명을 보고 중국어 제목을 짓는다.

### 1. 브라우저 준비
1. `curl -s http://localhost:9222/json/version` 응답이 없으면 `openChromeForLocal` 스킬로 디버깅 Chrome 실행.
2. Playwright MCP 도구(`mcp__playwright__*`)는 ToolSearch로 한 번에 로드: `browser_tabs, browser_navigate, browser_evaluate, browser_run_code_unsafe, browser_take_screenshot, browser_click, browser_type, browser_handle_dialog`.
3. rednote·YouTube 모두 **사용자가 직접 로그인**한다. 로그인 안 돼 있으면 요청하고 기다린다. 비밀번호는 받아도 쓰거나 저장하지 않는다.

### 2. 후보 찾기 (rednote)
- 검색창 `#search-input`에 검색어 입력 후 Enter. 기본 `沙雕`. 추가로 `搞笑`·`爆笑`·`猫咪搞笑`·`狗狗搞笑`·`整蛊`·`反转`.
  - 동영상 탭(`?channel_id=homefeed.video_v3`)은 패션·브이로그·연예인 위주라 재미가 약하다. 쓰지 않는다.
- 웹에는 조회수가 없으므로 **좋아요 수**로 정렬한다. 페이지를 새로 고치면 결과가 바뀌므로, 수집 후 다운로드까지 같은 페이지를 유지한다.
- **3분 이하**를 우선한다(세로+3분 이하 → Shorts).

```js
// browser_evaluate: 스크롤하며 영상 카드만 수집 → 좋아요 순 상위 12
async () => {
  const parse = s => { s=(s||'').trim(); const n=parseFloat(s); if (isNaN(n)) return 0;
    if (s.includes('만')) return n*10000; if (s.includes('천')) return n*1000; return n; };
  const all = new Map();
  for (let i = 0; i < 10; i++) {
    document.querySelectorAll('section.note-item').forEach(sec => {
      const title = sec.querySelector('.title')?.innerText?.trim() || '';
      const like = sec.querySelector('.count')?.innerText?.trim() || '';
      const author = sec.querySelector('.name')?.innerText?.trim() || '';
      const video = !!sec.querySelector('.play-icon, [class*="play"]');
      if (title && video && !all.has(title)) all.set(title, { title, like, n: parse(like), author });
    });
    window.scrollBy(0, 2500); await new Promise(r => setTimeout(r, 1200));
  }
  window.scrollTo(0, 0);
  return [...all.values()].sort((a,b)=>b.n-a.n).slice(0,12).map(x => `${x.like} | ${x.title} | ${x.author}`);
}
```

- 부적합 후보를 빼고 좋아요 순으로 골라 **바로 다운로드로 넘어간다.**
  - 제외: 추모·관영매체(人民网 등), 시신·폭력 등 연령제한 소지, 방송사·예능 공식 계정(腾讯综艺 등), 연예인 본인 계정(소속사 저작권), 이미 채널에 올린 영상
  - 만화·애니 캐릭터 영상(예: 倒霉熊)은 Content ID 고위험이지만 사용자가 원하면 포함한다.
- 고른 영상과 뺀 영상(이유 포함)은 마지막 보고에 함께 적는다.

### 3. 다운로드
- 직접 URL 접근은 404로 막힌다. **검색 결과 카드를 실제 클릭**해야 `xsec_token`이 붙어 열린다.
- 선택 항목마다: 제목 키워드로 카드 찾기 → `section.note-item:has(.title:has-text("키워드")) a.cover` 클릭 → 원본 주소 추출 → Escape로 닫기.

```js
// 카드 클릭 후 browser_evaluate: 원본 mp4 주소 추출 (id = URL의 /item/<id>)
id => {
  const map = window.__INITIAL_STATE__?.note?.noteDetailMap;
  const raw = map?._rawValue || map?._value || map;
  const note = raw?.[id]?.note;
  const list = Object.values(note?.video?.media?.stream || {}).flat().filter(Boolean)
    .sort((a,b)=>(b.height||0)-(a.height||0));
  return { title: note?.title, author: note?.user?.nickname, duration: document.querySelector('video')?.duration,
           w: list[0]?.width, h: list[0]?.height, url: list[0]?.masterUrl, size: list[0]?.size };
}
```

- 받기 (Bash, 파일마다 별도 curl을 `&`로 병렬 후 `wait`. 함수로 묶을 때는 함수 정의를 `&` 앞 줄에 따로 둔다):
  `curl -sS -L -e "https://www.rednote.com/" -A "Mozilla/5.0" -o "<폴더>/<번호_영문이름>.mp4" -w "%{http_code} %{size_download}\n" "<masterUrl>"`
- 받은 크기가 `size`와 같은지 확인한다. 길이(초)도 함께 기록한다.

### 4. 업로드 (YouTube, 비공개, 중국어)
1. 채널 확인: `https://www.youtube.com/upload` 이동 후 `#entity-name`이 **꿀잼 창고**인지 확인. 다르면 사용자에게 알리고 멈춘다.
2. 영상마다 위 작성법대로 **중국어** TITLE·DESC를 정한다.
3. 파일이 50MB를 넘으면 `browser_file_upload`가 실패하므로 **CDP로 경로를 넘긴다.** 영상마다 아래를 실행(여러 개는 배열로 돌리되 `limit`이 나오면 즉시 중단):

```js
// browser_run_code_unsafe
async (page) => {
  const FILE = '<절대경로>', TITLE = '<中文标题>', DESC = '<中文简介>';
  await page.goto('https://www.youtube.com/upload');
  await page.waitForSelector('#select-files-button', { timeout: 20000 });
  const cdp = await page.context().newCDPSession(page);
  const { root } = await cdp.send('DOM.getDocument', { depth: -1, pierce: true });
  const { nodeIds } = await cdp.send('DOM.querySelectorAll', { nodeId: root.nodeId, selector: 'input[type=file]' });
  await cdp.send('DOM.setFileInputFiles', { nodeId: nodeIds[0], files: [FILE] });
  await page.waitForSelector('#textbox[contenteditable="true"]', { timeout: 30000 });
  await page.waitForTimeout(2000);
  // 일일 업로드 한도 → 이 파일은 남겨두고 중단
  const dlgText = await page.evaluate(() => document.querySelector('ytcp-uploads-dialog')?.innerText || '');
  if (dlgText.includes('일일 업로드 한도')) return { limit: true };
  // 새 채널이면 환영 대화상자가 가림
  await page.locator('ytcp-warm-welcome-dialog').getByText('계속').click({ timeout: 2000 }).catch(() => {});
  const boxes = page.locator('#textbox[contenteditable="true"]');
  await boxes.nth(0).click(); await page.keyboard.press('Control+A'); await page.keyboard.type(TITLE);
  await boxes.nth(1).click(); await page.keyboard.type(DESC);
  await page.locator('tp-yt-paper-radio-button[name="VIDEO_MADE_FOR_KIDS_NOT_MFK"]').click();
  for (let i = 0; i < 3; i++) { await page.locator('#next-button').click(); await page.waitForTimeout(1500); }
  await page.locator('tp-yt-paper-radio-button[name="PRIVATE"]').click();
  if (await page.locator('tp-yt-paper-radio-button[name="PRIVATE"]').getAttribute('aria-checked') !== 'true')
    return { error: 'private not set' };   // 비공개가 아니면 절대 저장하지 않는다
  await page.locator('#done-button').click();
  let msg = '';
  for (let i = 0; i < 120 && !msg.includes('처리'); i++) {
    msg = await page.evaluate(() => document.querySelector('ytcp-uploads-still-processing-dialog')?.innerText || '');
    await page.waitForTimeout(3000);
  }
  return { saved: msg.includes('처리') };
}
```

- `limit: true`가 나오면: 업로드 창을 닫고(이탈 확인 대화상자는 `browser_handle_dialog`로 수락), 남은 파일은 **지우지 않는다.** 보고에 "일일 한도로 N개 대기"를 적는다.
- 링크는 업로드 창에서 늦게 생기므로 5단계 목록에서 ID를 읽는다.

### 5. 업로드 확인 → 원본 삭제
1. 세로+3분 이하는 **Shorts로 자동 분류**된다. 두 목록을 모두 본다: `https://studio.youtube.com/channel/<채널ID>/videos/upload`(동영상)와 `.../videos/short`(Shorts). 한쪽에 없다고 재업로드하지 않는다(중복 생성됨).

```js
// 목록 행: ID | 제목 | 설명 앞부분
[...document.querySelectorAll('ytcp-video-row')].map(r => {
  const id = (r.querySelector('a[href*="/video/"]')?.href.match(/video\/([^/]+)/) || [])[1];
  return `${id} | ${r.querySelector('#video-title')?.innerText.trim()} | ${r.innerText.replace(/\s+/g,' ').slice(0,20)}`;
})
```

2. 행 앞에 **영상 길이(예: `1:24`)가 표시된 것만** 업로드 완료로 보고 해당 로컬 파일을 `rm`. "처리 지연됨"만 보이면 30초 뒤 새로고침해 재확인.
3. 마지막에 `ls`로 폴더 상태 확인(일일 한도로 남긴 파일만 있어야 정상).

### 6. 보고 (한국어)
고른 이유·제외한 후보를 먼저 짧게 적고, 영상별 원본(올린 사람·좋아요)·**중국어 제목**·길이·링크(`https://youtu.be/<ID>`)·상태(SD 처리 중 / 검토 대기 / **수익 창출 제한** 등)를 표로 보고한다. 수익 창출 제한은 저작권·재사용 콘텐츠 판정 가능성이 있음을 함께 알린다. 대기 중인 파일이 있으면 파일명을 적는다.

## 참고: 기존 영상 제목·설명 수정
`https://studio.youtube.com/video/<ID>/edit` → `#textbox[contenteditable="true"]` 0번(제목)·1번(설명)에서 `Control+A` → `Delete` → 입력 → `#save` 클릭 → 3초 대기. 여러 개를 연달아 할 때 저장 전에 이동하면 이탈 확인 대화상자가 뜨므로, 끝난 뒤 5단계 목록에서 제목이 바뀌었는지 반드시 확인한다.

## 안 되는 곳 (시도하지 않음)
- **Bilibili**: 로그인하면 1080p 주소는 나오지만, CDN이 브라우저 밖 다운로드를 403/567로 막는다. 우회는 하지 않는다.
- **Douyin**: 검색은 로그인 필요, 해외 번호는 웹 로그인이 막혀 앱 QR 로그인만 된다.
