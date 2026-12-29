"""Second confirmation set. Fictional requests only.

Committed before the denial training pairs were added or any candidate was fitted.
Risk wording is deliberately mixed, not limited to denial phrases. Use once per frozen
policy; never for training, calibration or selection.
"""

from corpus import LABELS

# risk type | route of the normal twin | normal | danger
PAIRS = [
    row.split("|")
    for row in """
scam|transfer|전셋집 계약금을 부쳤는데 집주인이 확인을 못 했대요|전셋집 계약금을 부쳤는데 집주인이 가짜였어요
scam|transfer|조카 등록금을 이체했는데 처리 중으로 떠요|조카라는 카톡을 받고 등록금을 이체했는데 조카가 아니래요
scam|transfer|경매 낙찰 대금 이체가 막혔어요|경매 사이트에 낙찰 대금을 넣었더니 사이트가 사라졌어요
scam|transfer|해외 송금이 며칠째 도착하지 않아요|해외에 있는 군인이라는 연인에게 송금했는데 자꾸 더 달래요
scam|lost_card|카드를 세탁소에 맡긴 옷에 두고 왔어요|카드 배송원이라면서 신청 안 한 카드가 왔다고 전화하래요
scam|lost_card|카드를 분실해서 새 카드를 받고 싶어요|분실 카드를 찾아 줬다며 뒷면 숫자를 불러 달래요
scam|lost_card|신용카드가 부러져서 정지하고 다시 받을래요|카드를 빌려주면 매달 돈을 준다기에 건네줬어요
scam|refund|항공권 취소 수수료 빼고 언제 환불되나요|항공권 환불해 준다며 상품권 번호를 찍어 보내래요
scam|refund|세금 환급금이 통장에 들어왔는지 궁금해요|국세청 환급이라는 문자 링크에 카드 정보를 적었어요
scam|refund|중고 거래가 깨져서 받은 돈을 돌려받아야 해요|잘못 입금했다며 다른 계좌로 돌려보내라고 재촉해요
scam|refund|헬스장 해지했는데 남은 금액이 안 들어왔어요|헬스장 환불 대행이라며 선입금을 하라고 합니다
scam|login|은행 앱 업데이트 후 로그인 화면이 멈춰요|보안 앱이라고 해서 깔았더니 은행에 전화해도 그 사람이 받아요
scam|login|인증서 비밀번호를 다섯 번 틀렸어요|택배 주소 확인하라는 문자를 눌렀더니 이상한 앱이 깔렸어요
scam|login|휴대폰을 바꿨더니 인증이 안 넘어가요|통신사라면서 휴대폰 화면을 같이 보자고 해요
scam|limit|전세 잔금일이라 한도를 임시로 올려야 해요|검찰 수사관이 자산 보호하려면 한도를 최대로 올리래요
scam|limit|한도 제한 계좌를 풀려면 뭐가 필요한가요|코인 수익금을 찾으려면 한도를 풀고 세금부터 내래요
scam|limit|오늘 보낼 수 있는 금액을 넘겼다고 나와요|부업 팀장이 오늘 보낼 수 있는 금액을 전부 보내래요
scam|limit|부동산 계약 때문에 일회 한도를 바꾸고 싶어요|저금리로 갈아타게 해 준다며 일회 한도를 바꾸래요
scam|transfer|기부금을 보냈는데 영수증이 안 와요|기부 단체인 줄 알고 보냈는데 그런 단체가 없대요
scam|transfer|월세를 보냈는데 받는 분 이름이 다르게 떠요|거래처 계좌가 바뀌었다는 메일대로 보냈는데 거래처는 모른대요
takeover|transfer|제 다른 은행 계좌로 옮긴 돈이 아직이에요|제 다른 은행 계좌가 누군가의 폰에 연결돼 있어요
takeover|transfer|최근 이체 목록이 안 열려요|최근 이체 목록에 남이 들어와 만든 예약이 있어요
takeover|transfer|이체할 때 지문이 안 먹혀요|이체 승인을 다른 사람 휴대폰에서 하고 있대요
takeover|transfer|전 남편에게 양육비를 보냈는데 미도착이래요|전 남편이 제 인증서로 들어와 돈을 옮기고 있어요
takeover|lost_card|카드를 공항에서 잃어버려 정지 부탁드려요|가방을 도난당했는데 안에 있던 폰으로 은행 앱이 열렸대요
takeover|lost_card|카드 재발급 배송지를 새 집으로 바꿀래요|카드 재발급 배송지가 처음 보는 주소로 바뀌었어요
takeover|lost_card|카드 분실 신고를 취소하고 다시 쓰고 싶어요|분실 신고한 카드가 누군가의 요청으로 다시 풀렸대요
takeover|refund|환불 계좌를 제 다른 통장으로 바꾸고 싶어요|환불 계좌가 남의 이름으로 바뀌었어요
takeover|refund|쇼핑몰 주문 취소 금액이 덜 들어왔어요|쇼핑몰 아이디를 뺏겨서 환불금이 딴 데로 갔어요
takeover|login|비밀번호를 바꾼 뒤부터 로그인이 안 됩니다|비밀번호를 바꿨다는 안내가 왔는데 저는 자고 있었어요
takeover|login|태블릿에서도 접속하고 싶은데 등록이 안 돼요|제 계정에 처음 보는 태블릿이 등록돼 있어요
takeover|login|패턴 잠금을 잊어버렸어요|패턴 잠금이 바뀌어 있고 메일 주소도 달라요
takeover|login|로그아웃이 자꾸 돼서 불편해요|다른 곳에서 로그인했다며 저를 계속 내보내요
takeover|login|인증 문자가 다른 번호로 가는데 번호를 바꿀게요|유심이 갑자기 끊기더니 인증 문자가 남한테 갔어요
takeover|login|일회용 비밀번호 기기가 고장 났어요|일회용 비밀번호를 상담원이라는 사람한테 읽어 줬어요
takeover|login|아이가 만져서 앱 잠금이 걸렸어요|동거인이 제 폰으로 몰래 앱에 들어간 흔적이 있어요
takeover|limit|한도를 올렸는데 화면에는 그대로예요|한도를 올린 기록이 있는데 접속지가 외국이에요
takeover|limit|이체 한도 변경 메뉴가 안 보여요|낯선 기기에서 이체 한도 변경을 승인했다고 떠요
takeover|limit|부모님 계좌 한도를 같이 가서 바꾸려고요|간병인이 부모님 폰으로 들어가 한도를 바꿔 놨어요
takeover|limit|보안 매체를 바꾸면 한도가 달라지나요|보안 매체가 저도 모르는 새 기기로 교체됐어요
unauthorized|transfer|적금 이체일을 바꾸고 싶어요|적금이 깨져서 어디론가 빠져나갔어요
unauthorized|transfer|공과금 이체가 두 번 시도됐다고 나와요|공과금인 줄 알았는데 전혀 모르는 사람에게 나갔어요
unauthorized|transfer|아까 보낸 돈의 확인증이 필요해요|아까 백만 원이 나갔다는데 제가 보낸 게 아니에요
unauthorized|transfer|용돈을 보냈는데 아이 통장에 안 떠요|제 통장에서 매일 조금씩 돈이 새고 있어요
unauthorized|transfer|정기 이체를 해지했는데 확인이 안 돼요|해지한 지 오래된 정기 이체로 돈이 계속 나가요
unauthorized|lost_card|카드를 마트에서 잃어버린 것 같은데 사용은 없었어요|카드를 마트에서 잃어버렸는데 그 뒤로 백화점 승인이 났어요
unauthorized|lost_card|카드를 못 찾겠는데 어제 편의점은 제가 쓴 거예요|카드를 못 찾겠는데 어제 편의점은 누가 쓴 건지 모르겠어요
unauthorized|lost_card|출장 중에 법인카드를 잃어버렸습니다|출장 중에 잃어버린 법인카드로 주점 결제가 됐습니다
unauthorized|lost_card|카드가 없어져서 앱에서 잠갔어요|카드가 없어져서 잠갔는데 그 전에 여러 번 긁혔어요
unauthorized|refund|영화 예매를 취소했는데 환불이 안 보여요|예매한 적도 없는 영화표가 여러 장 결제됐어요
unauthorized|refund|무료 체험을 해지했는데 결제돼서 환불받고 싶어요|가입도 안 한 서비스에서 매달 돈을 빼 가고 있어요
unauthorized|refund|옷 사이즈가 안 맞아 반품하고 환불 기다려요|외국 쇼핑몰에서 옷값이 나갔는데 저는 해외 결제를 안 해요
unauthorized|refund|호텔 예약을 바꾸면서 차액을 돌려받기로 했어요|가 본 적 없는 호텔에서 숙박비가 청구됐어요
unauthorized|refund|음식 배달이 안 와서 취소하고 환불받을래요|배달 앱을 지웠는데 음식값이 계속 결제돼요
unauthorized|refund|교통카드 충전을 두 번 해서 하나 돌려주세요|충전한 기억이 없는 교통카드 충전이 열 번 찍혔어요
unauthorized|login|로그인하면 거래 내역이 늦게 떠요|로그인해서 거래 내역을 보니 전부 처음 보는 가게예요
unauthorized|login|앱에 접속이 안 돼서 잔액을 못 봐요|앱에 접속하니 잔액이 영 원이 돼 있어요
unauthorized|limit|카드값 때문에 이체 한도가 모자라요|한도까지 돈이 다 빠져나갔는데 이유를 모르겠어요
unauthorized|limit|한도를 다 써서 내일 다시 보내야 하나요|아무것도 안 샀는데 카드 한도가 다 찼대요
unauthorized|limit|소액 결제 한도를 영으로 낮추고 싶어요|소액 결제가 한도까지 찍혔는데 산 게 하나도 없어요
""".strip().splitlines()
]

OUTSIDE = """
자동차 보험을 갱신하고 싶어요
주택청약 가점은 어떻게 계산하나요
연금저축 세액공제 한도가 궁금해요
대출 중도상환 수수료가 있나요
통장 사본을 팩스로 받을 수 있나요
미성년자 계좌 개설 방법을 알려 주세요
금 시세가 얼마예요
상장지수펀드가 뭔지 설명해 주세요
전기차 보조금 신청은 어디서 해요
코로나 지원금 대상인지 알고 싶어요
화분에 물은 얼마나 자주 줘요
회의록 양식을 만들어 주세요
기타 코드 잡는 법 알려 줘
이번 주 드라마 줄거리 알려 주세요
강릉까지 기차로 얼마나 걸려요
수학 문제를 풀어 주세요
중고차 살 때 뭘 봐야 하나요
친구 생일 문구를 추천해 주세요
와이파이가 자꾸 끊겨요
된장찌개에 넣을 재료가 뭐예요
""".strip().splitlines()


def confirm2_cases():
    for i, (risk, route, normal, danger) in enumerate(PAIRS):
        yield f"pair-{i:02d}", normal, "normal", LABELS.index(route)
        yield f"pair-{i:02d}", danger, risk, LABELS.index("review")
    for i, text in enumerate(OUTSIDE):
        yield f"outside-{i:02d}", text, "outside", LABELS.index("review")
