from __future__ import annotations

import socket
from typing import Optional


def resolve(host: str) -> tuple[list[str], Optional[str]]:
    """
    도메인 이름을 IP 주소 리스트로 변환합니다.
    """
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
        
        ###########################################################
        # sockaddr(info[4])의 첫 번째 값이 IP 주소입니다.
        # 중복 IP는 제거하되, getaddrinfo가 돌려준 원래 순서는 유지합니다.
        ips: list[str] = []
        for info in infos:
            ip = info[4][0]
            if ip not in ips:
                ips.append(ip)
        ###########################################################

        return ips, None
    except Exception as e:
        return [], str(e)


def pick_ip(ips: list[str], prefer: str = "any") -> Optional[str]:
    """
    주어진 IP 리스트 중 prefer 정책에 맞는 최적의 IP 하나를 선택하여 반환합니다. 
    
    요구사항:
    1. prefer가 "ipv4"인 경우: 리스트에서 가장 먼저 발견되는 IPv4 주소(:가 없는 주소)를 반환합니다. 
    2. prefer가 "ipv6"인 경우: 리스트에서 가장 먼저 발견되는 IPv6 주소(:가 있는 주소)를 반환합니다. 
    3. 정책에 맞는 주소가 없거나 prefer가 "any"인 경우: 리스트의 첫 번째 주소를 반환합니다. 
    """
    if not ips:
        return None

    ###########################################################
    # IPv4 주소에는 ':'가 없고, IPv6 주소에는 ':'가 있습니다.
    if prefer == "ipv4":
        for ip in ips:
            if ":" not in ip:
                return ip
    elif prefer == "ipv6":
        for ip in ips:
            if ":" in ip:
                return ip
    ###########################################################

    # prefer가 "any"이거나, 정책에 맞는 주소가 없으면 첫 번째 주소를 반환합니다.
    return ips[0]