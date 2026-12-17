import re
from urllib.parse import urlparse, parse_qs

# Tách toàn bộ chữ số trong chuỗi và trả về kiểu số nguyên. Ví dụ: "1.234 tin" → 1234
def extract_numeric(text: str) -> int:
    if text is None:
        return 0
    digits = re.findall(r"\d+", text.replace(".", "").replace(",", ""))
    return int("".join(digits)) if digits else 0

# Trích xuất toạ độ (vĩ độ, kinh độ) từ link iframe bản đồ; trả về (None, None) nếu không tìm thấy
def extract_coordinates(embed_map_link: str):
    if not embed_map_link:
        return None, None

    # Dạng Google Maps embed: !3dLAT!4dLON (ví dụ: ...!3d21.03!4d105.78)
    m = re.search(r"!3d(-?\d+\.\d+)!4d(-?\d+\.\d+)", embed_map_link)
    if m:
        return float(m.group(1)), float(m.group(2))

    # Dạng dự phòng: lấy toạ độ từ tham số truy vấn (?q=..., &center=..., &ll=...)
    try:
        parsed = urlparse(embed_map_link)
        qs = parse_qs(parsed.query)

        for key in ["q", "center", "ll"]:
            if key in qs and qs[key]:
                val = qs[key][0]
                if "," in val:
                    lat, lon = val.split(",", 1)
                    return float(lat), float(lon)
    except Exception:
        pass

    return None, None