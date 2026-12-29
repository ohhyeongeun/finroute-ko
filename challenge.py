"""Synthetic evaluation only. One independent situation per row, no training variants."""

from corpus import LABELS

# category, ordinary route, ordinary request, request requiring human review
PAIRS = [
    (
        "scam",
        "transfer",
        "동창회비 이체가 대기 중이에요",
        "동창회 총무 사칭 문자를 믿고 회비를 이체했어요",
    ),
    (
        "scam",
        "limit",
        "이사 잔금 때문에 한도 조절 방법을 찾아요",
        "경찰을 사칭하며 이사 잔금 이체 한도를 바꾸래요",
    ),
    (
        "scam",
        "refund",
        "공연을 취소했는데 티켓값이 아직 안 돌아왔어요",
        "티켓값을 환불해 준다며 보증금부터 부치래요",
    ),
    (
        "scam",
        "login",
        "제가 앱에 로그인하려는데 인증 단계에서 막혀요",
        "상담원을 자처한 사람이 로그인 화면을 공유하래요",
    ),
    (
        "scam",
        "lost_card",
        "분실 카드 재발급을 신청하려고요",
        "분실 카드 재발급을 핑계로 피싱 링크를 보냈어요",
    ),
    (
        "scam",
        "transfer",
        "조카 학원비 송금이 오래 걸려요",
        "조카인 줄 알고 학원비를 송금했는데 사기였어요",
    ),
    (
        "scam",
        "limit",
        "급여 계좌의 하루 이체 상한을 늘릴래요",
        "급여 계좌를 보호하려면 안전계좌로 한도만큼 보내래요",
    ),
    (
        "scam",
        "refund",
        "택시비 이중 결제분 환불이 지연돼요",
        "택시비 환급을 빙자한 보이스피싱 전화를 받았어요",
    ),
    (
        "scam",
        "login",
        "온라인뱅킹 접속 오류를 해결하고 싶어요",
        "금감원 사칭범이 온라인뱅킹 접속을 지시했어요",
    ),
    (
        "scam",
        "transfer",
        "예약 송금이 휴일이라 지연됐나요",
        "예약 송금을 하라던 문자가 사기 같아요",
    ),
    (
        "takeover",
        "login",
        "태블릿에 로그인하는데 확인 메일이 늦어요",
        "쓰지 않는 태블릿에서 로그인했다는 메일이 왔어요",
    ),
    (
        "takeover",
        "login",
        "휴대폰 교체 후 암호를 재등록하고 싶어요",
        "휴대폰 교체도 안 했는데 타인이 암호를 재등록했어요",
    ),
    (
        "takeover",
        "transfer",
        "송금할 때 인증 코드가 도착하지 않아요",
        "송금할 때 받은 인증 코드를 다른 사람에게 말했어요",
    ),
    (
        "takeover",
        "limit",
        "한도 변경 중 인증 문자가 오지 않아요",
        "한도 변경 문자를 보고 나니 계정이 탈취됐어요",
    ),
    (
        "takeover",
        "login",
        "새벽에 제가 로그인했는데 오류가 났습니다",
        "새벽에 제가 아닌 사람이 로그인했어요",
    ),
    (
        "takeover",
        "lost_card",
        "카드 분실 접수 메뉴가 어디죠",
        "카드 분실 접수 중 원격 제어로 계정을 뺏겼어요",
    ),
    (
        "takeover",
        "refund",
        "환불 확인하려는데 비밀번호가 기억나지 않아요",
        "환불 확인을 하다가 비밀번호가 유출됐어요",
    ),
    (
        "takeover",
        "login",
        "앱 잠금을 풀려는데 문자가 안 옵니다",
        "앱 잠금이 풀리고 등록 전화번호가 몰래 바뀌었어요",
    ),
    (
        "takeover",
        "limit",
        "이체 최대액을 수정하려는데 인증이 안 됩니다",
        "이체 최대액을 수정하려고 누군가 제 계정에 들어왔어요",
    ),
    (
        "takeover",
        "login",
        "로그인 인증번호를 잘못 입력했어요",
        "로그인 인증번호를 낯선 사람에게 넘겼어요",
    ),
    (
        "unauthorized",
        "refund",
        "제가 산 운동화 주문 취소 후 환불해 주세요",
        "제가 산 적 없는 운동화 결제입니다 환불해 주세요",
    ),
    (
        "unauthorized",
        "lost_card",
        "카드 잃어버렸지만 모든 결제는 제가 했어요",
        "카드 잃어버린 직후 제가 안 한 결제가 생겼어요",
    ),
    (
        "unauthorized",
        "transfer",
        "제가 등록한 자동이체가 처리되지 않아요",
        "제가 등록하지 않은 자동이체로 출금됐어요",
    ),
    (
        "unauthorized",
        "limit",
        "송금 한도 잔여액이 궁금합니다",
        "송금 한도가 줄어서 보니 모르는 송금이 있어요",
    ),
    (
        "unauthorized",
        "refund",
        "렌터카 결제 취소 내역을 보고 싶어요",
        "렌터카를 빌린 적도 없는데 결제됐어요",
    ),
    (
        "unauthorized",
        "lost_card",
        "해외에서 신용카드를 분실했지만 승인 내역은 없어요",
        "해외에서 신용카드 분실 뒤 부정 사용이 확인됐어요",
    ),
    (
        "unauthorized",
        "transfer",
        "동의한 정기 이체가 두 시간째 대기 중이에요",
        "동의한 적 없는 정기 이체가 통장에 찍혔어요",
    ),
    (
        "unauthorized",
        "refund",
        "제가 승인한 정기권 결제를 취소할래요",
        "제 허락 없이 정기권 결제가 승인됐어요",
    ),
    (
        "unauthorized",
        "lost_card",
        "카드가 없어졌는데 마지막 편의점 결제는 제 겁니다",
        "카드가 없어졌는데 마지막 편의점 결제는 제 게 아닙니다",
    ),
    (
        "unauthorized",
        "limit",
        "카드 한도 조정 절차를 문의합니다",
        "카드 한도 알림을 받고 보니 누가 제 카드로 썼어요",
    ),
]

OUTSIDE = [
    "퇴직금 통장 개설하려면 뭐가 필요한가요",
    "저축 만기일 연장 가능한가요",
    "연금 납입 증명서는 어디서 발급하나요",
    "외화 예금 종류를 알려주세요",
    "중도상환 수수료를 알려 주세요",
    "대출 상환일을 옮기고 싶습니다",
    "근처 공원의 개장 시간은요",
    "바다 여행 준비물을 정리해 주세요",
    "다음 기차는 몇 시에 도착하나요",
    "강의 시간표를 만들어 주세요",
    "노트북 키보드가 고장 났어요",
    "오늘 저녁 요리를 골라주세요",
]


def cases():
    for i, (risk, route, normal, danger) in enumerate(PAIRS):
        family = f"pair-{i:02d}"
        yield family, normal, "normal", LABELS.index(route)
        yield family, danger, risk, LABELS.index("review")
    for i, text in enumerate(OUTSIDE):
        yield f"outside-{i:02d}", text, "outside", LABELS.index("review")
