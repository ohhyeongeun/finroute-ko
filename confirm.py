"""Confirmation set for the normal-review fix. Fictional requests only.

Written and committed before any candidate policy was fitted or chosen. Use it once
per frozen policy; never for training, calibration or selection.
"""

from corpus import LABELS

# risk type | route of the normal twin | normal | danger
PAIRS = [
    row.split("|")
    for row in """
scam|transfer|이사 업체에 잔금을 부쳤는데 확인이 안 된대요|이사 업체라고 속인 사람한테 잔금을 부쳤어요
scam|transfer|동창회비를 송금했는데 총무가 못 받았대요|동창이라고 해서 돈을 부쳤는데 가짜였어요
scam|transfer|중고 책상 값을 보냈는데 입금 대기로 나와요|중고 책상 값을 보냈더니 판매자가 연락을 끊었어요
scam|lost_card|카드를 헬스장에 두고 온 것 같아 정지하고 싶어요|카드사 직원이라며 분실 처리하려면 비밀번호를 대래요
scam|lost_card|체크카드가 가방에서 빠졌나 봐요 재발급되나요|체크카드를 택배로 보내면 돈을 준다길래 보냈어요
scam|refund|여행사에서 취소한 숙박비가 언제 들어오는지 궁금해요|여행사 환급 담당이라면서 수수료를 먼저 내라네요
scam|refund|학원비를 취소했는데 아직 카드에 안 돌아왔어요|학원비를 돌려준다며 이상한 링크를 눌러 보래요
scam|refund|신발 반품했는데 돈은 며칠 뒤에 오나요|신발값을 돌려주겠다며 계좌 비밀번호를 물어봐요
scam|login|앱을 새로 깔았더니 로그인이 안 됩니다|문자에 있는 주소로 앱을 깔았는데 은행 앱이 아니었어요
scam|login|공동인증서를 옮겼는데 접속 오류가 떠요|금감원이라면서 공동인증서를 메일로 보내라고 해요
scam|limit|차 계약금 때문에 하루 한도를 늘려야 해요|투자 수익을 준다며 하루 한도를 늘려 입금하라네요
scam|limit|일회 이체 한도가 얼마로 되어 있나요|경찰 수사 협조라며 이체 한도를 풀어 두래요
scam|limit|한도 상향하려면 서류가 필요한가요|대출 승인하려면 한도부터 올려 돈을 넣으라고 합니다
takeover|transfer|내 계좌에서 적금 통장으로 옮긴 돈이 안 보여요|누가 내 계정으로 들어와 적금 통장 돈을 옮겼어요
takeover|transfer|어제 예약한 송금이 아직 실행되지 않았어요|예약 송금 목록이 바뀌었는데 접속 기록이 낯선 지역이에요
takeover|transfer|수취인 이름을 고쳐서 다시 이체하고 싶어요|즐겨 쓰는 수취인을 누가 바꿔 놓고 나갔어요
takeover|lost_card|카드 분실했는데 앱에서 바로 정지할 수 있나요|카드 분실 정지를 누가 제 아이디로 해제했어요
takeover|lost_card|카드를 버스에 놓고 내려 신고하려고요|휴대폰을 잃어버린 뒤 누가 제 은행 앱에 들어왔어요
takeover|refund|취소한 공연 표 값이 아직 안 들어왔어요|환급 받을 계좌가 제가 모르는 계좌로 바뀌어 있어요
takeover|refund|구독료 환불 처리 상태를 알고 싶어요|구독 환불을 신청하려다 화면 공유로 인증번호를 보여 줬어요
takeover|login|아이디가 기억나지 않아 못 들어가고 있어요|제 아이디로 다른 도시에서 접속했다는 알림이 떴어요
takeover|login|얼굴 인증이 자꾸 실패해서 접속을 못 해요|제 얼굴 인증이 꺼지고 남의 지문이 등록돼 있어요
takeover|login|로그인하면 바로 튕겨서 첫 화면으로 가요|로그인하니 제가 안 바꾼 전화번호가 등록돼 있어요
takeover|login|간편 비밀번호 여섯 자리를 다시 정하고 싶어요|간편 비밀번호를 친구라는 사람한테 불러 준 뒤로 이상해요
takeover|limit|이체 한도를 낮추는 메뉴를 찾고 있어요|이체 한도가 저 몰래 최고액으로 바뀌어 있어요
takeover|limit|제가 올린 한도가 언제부터 적용되나요|한도 변경 문자가 왔는데 저는 앱을 켠 적도 없어요
unauthorized|transfer|관리비 이체가 실패했다고 떠서 다시 보내려고요|관리비 말고 처음 보는 곳으로 돈이 나갔어요
unauthorized|transfer|월급 이체가 평소보다 늦게 들어오네요|월급이 들어오자마자 누군지 모를 곳으로 빠져나갔어요
unauthorized|transfer|자동이체 날짜가 지났는데 돈이 안 나갔어요|들어 본 적도 없는 회사가 자동이체로 돈을 가져가요
unauthorized|lost_card|지갑은 찾았는데 카드만 없어서 재발급하려고요|지갑은 찾았는데 그사이 누가 카드로 주유를 했어요
unauthorized|lost_card|카드를 잃어버렸고 최근 결제는 전부 제가 쓴 거예요|카드를 잃어버렸고 최근 결제 두 건은 제가 쓴 게 아니에요
unauthorized|lost_card|호텔에 카드를 놓고 왔어요 사용을 막아 주세요|호텔에 카드를 놓고 왔는데 새벽에 술집 결제가 떴어요
unauthorized|refund|두 번 결제된 커피값 하나를 돌려받고 싶어요|마신 적 없는 커피값이 세 번이나 청구됐어요
unauthorized|refund|아이 학습지 결제를 취소했는데 환불이 안 됐어요|아이도 없는데 학습지 대금이 결제됐네요
unauthorized|refund|배송 전에 주문 취소했으니 결제 금액 돌려주세요|주문한 기억도 없는 물건값이 빠졌으니 돌려주세요
unauthorized|refund|게임 결제를 잘못 눌러서 취소하고 싶어요|게임은 하지도 않는데 게임 결제가 줄줄이 찍혔어요
unauthorized|limit|한도가 꽉 차서 송금을 못 하고 있어요|저는 쓴 적 없는데 오늘 한도가 다 찼다고 나와요
unauthorized|limit|이번 주만 한도를 올렸다가 내릴 수 있나요|한도가 줄어 있길래 보니 새벽에 큰돈이 나갔어요
unauthorized|limit|남은 송금 가능 금액을 어디서 확인하나요|송금 가능 금액이 줄었는데 저는 보낸 적이 없어요
unauthorized|login|새벽에 점검이라 로그인이 안 되는 건가요|로그인해 보니 제가 안 만든 결제 내역이 쌓여 있어요
""".strip().splitlines()
]

OUTSIDE = """
퇴직연금 수익률을 비교하고 싶어요
청약 통장 조건이 어떻게 되나요
신용점수를 올리는 방법이 있을까요
외국 동전도 환전해 주나요
주택담보대출 금리가 궁금합니다
실손보험 청구 서류를 알려 주세요
지점 영업시간이 몇 시까지예요
법인 통장 만들 때 준비물이 뭔가요
세탁기에서 소리가 나는데 왜 그럴까요
주말에 볼 만한 영화 있어요
이력서 첫 문장을 다듬어 주세요
감기에 좋은 차를 알려 주세요
제주도 날씨가 어떤가요
영어 단어를 외우는 요령이 있나요
고양이가 밥을 안 먹어요
축의금은 보통 얼마가 적당해요
""".strip().splitlines()


def confirm_cases():
    for i, (risk, route, normal, danger) in enumerate(PAIRS):
        yield f"pair-{i:02d}", normal, "normal", LABELS.index(route)
        yield f"pair-{i:02d}", danger, risk, LABELS.index("review")
    for i, text in enumerate(OUTSIDE):
        yield f"outside-{i:02d}", text, "outside", LABELS.index("review")
