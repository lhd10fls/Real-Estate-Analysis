import time
import csv
import math
import random
import os

import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from selenium.webdriver.support.wait import WebDriverWait
from selenium.webdriver.support import expected_conditions as ec

from utils import extract_numeric, extract_coordinates

# ==========
# SETTINGS
# ==========
OUTPUT_CSV = "data/raw/batdongsan_com_vn.csv"

START_I = 439
END_I = 500
PAGE_SIZE = 20

DELAY_PAGE = (2.0, 5.0)
DELAY_DETAIL = (1.5, 4.0)
DELAY_SCROLL = (0.2, 0.6)

property_types_links = {
    "Căn hộ chung cư": "https://batdongsan.com.vn/ban-can-ho-chung-cu",
    "Nhà riêng": "https://batdongsan.com.vn/ban-nha-rieng",
    "Nhà biệt thự, liền kề": "https://batdongsan.com.vn/ban-nha-biet-thu-lien-ke",
    "Nhà mặt phố": "https://batdongsan.com.vn/ban-nha-mat-pho",
}

FIELDS = [
    "price","area","n_bedrooms","n_bathrooms","n_floors",
    "legal","interior","facing_direction","balcony_direction",
    "front_width","front_road_width","title",
    "latitude","longitude","verified",
    "location","location_details",
    "property_type","date_of_posting","url"
]

# ==========
# HELPERS
# ==========
# Nghỉ ngẫu nhiên trong khoảng [a, b] giây để giống thao tác người dùng thật, tránh bị chặn
def sleep_rand(a_b):
    time.sleep(random.uniform(a_b[0], a_b[1]))

# Tạo thư mục chứa file CSV đầu ra nếu chưa tồn tại
def ensure_outdir():
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

# Khởi tạo trình duyệt Chrome bằng undetected_chromedriver để hạn chế bị phát hiện bot
def build_driver():
    options = uc.ChromeOptions()
    options.add_argument("--start-maximized")
    options.add_argument("--disable-infobars")
    options.add_argument("--disable-extensions")
    options.add_argument("--disable-notifications")
    options.add_argument("--no-first-run")
    options.add_argument("--no-service-autorun")
    options.add_argument("--password-store=basic")

    driver = uc.Chrome(options=options)
    return driver

# Ghi nối thêm các dòng dữ liệu vừa crawl vào OUTPUT_CSV
def write_rows(rows):
    ensure_outdir()
    file_exists = os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0
    fields = FIELDS
    if file_exists:
        # Nếu file đã có sẵn, kiểm tra cấu trúc cột phải khớp FIELDS và giữ nguyên thứ tự cột cũ
        with open(OUTPUT_CSV, 'r', encoding='utf-8-sig', newline='') as existing:
            header = next(csv.reader(existing))
        if len(header) != len(FIELDS) or set(header) != set(FIELDS):
            raise ValueError('Existing CSV schema differs from FIELDS; write to a new file.')
        fields = header
    with open(OUTPUT_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)

# ==========
# MAIN
# ==========
# Hàm chính: duyệt luân phiên từng loại nhà và từng trang, mở chi tiết từng tin để lấy thông tin rồi lưu CSV
def main():
    driver = build_driver()

    try:
        keys = list(property_types_links.keys())

        for i in range(START_I, END_I):
            all_data = []

            # Chia vòng lặp luân phiên giữa các loại nhà để các trang được crawl đều nhau
            current_type = keys[i % len(keys)]
            current_link = property_types_links[current_type]
            current_page_num = i // len(keys) + 1

            list_url = f"{current_link}/p{current_page_num}?sortValue=8"
            print(f"\n=== i={i} | type={current_type} | page={current_page_num} ===")

            # Mở trang danh sách tin đăng; nếu bị chuyển hướng thì tải lại
            driver.get(list_url)
            sleep_rand(DELAY_PAGE)

            if current_link not in driver.current_url:
                print("⚠️ Redirect detected, reload list page")
                driver.get(list_url)
                sleep_rand(DELAY_PAGE)

            # Chờ phần tử hiển thị tổng số tin xuất hiện rồi đọc tổng số kết quả
            WebDriverWait(driver, 60).until(
                ec.presence_of_element_located(
                    (By.CSS_SELECTOR, ".re__srp-total-count.js__srp-total-result")
                )
            )

            try:
                count_text = driver.find_element(
                    By.CSS_SELECTOR,
                    ".re__srp-total-count.js__srp-total-result #count-number"
                ).text
                num_results = int(extract_numeric(count_text))
            except:
                print("⚠️ Cannot read result count, skip")
                continue

            # Nếu số trang hiện tại vượt quá tổng số trang có thật thì bỏ qua
            if math.ceil(num_results / PAGE_SIZE) < current_page_num:
                print("✅ No more pages")
                continue

            cards = driver.find_elements(By.CLASS_NAME, "re__card-info")
            if not cards:
                print("⚠️ No cards found")
                continue

            # Duyệt từng tin trên trang hiện tại
            for j in range(min(PAGE_SIZE, len(cards))):
                new_line = {k: None for k in FIELDS}
                new_line["property_type"] = current_type

                # Tìm lại danh sách card sau mỗi lần driver.back() vì DOM cũ đã mất hiệu lực
                cards = driver.find_elements(By.CLASS_NAME, "re__card-info")
                if j >= len(cards):
                    break

                page_result = cards[j]

                # Lấy khu vực (quận, tỉnh) hiển thị ngay trên thẻ danh sách
                try:
                    new_line["location"] = page_result.find_elements(
                        By.CSS_SELECTOR, ".re__card-location > *"
                    )[1].text.strip()
                except:
                    pass

                # Cuộn tới tiêu đề tin và click để mở trang chi tiết
                try:
                    link_el = page_result.find_element(By.CLASS_NAME, "re__card-title")
                    driver.execute_script(
                        "arguments[0].scrollIntoView({block: 'center'});", link_el
                    )
                    sleep_rand((0.3, 0.8))
                    link_el.click()
                except:
                    continue

                sleep_rand(DELAY_DETAIL)
                new_line["url"] = driver.current_url

                # Nếu URL mở ra không đúng chuyên mục đang crawl thì quay lại và bỏ qua
                if current_link not in new_line["url"]:
                    print("⚠️ Invalid URL, skip")
                    driver.back()
                    sleep_rand((1.0, 2.0))
                    continue

                # Lấy tiêu đề và địa chỉ chi tiết của tin đăng
                try:
                    new_line["title"] = driver.find_element(
                        By.CSS_SELECTOR,
                        ".re__pr-title.pr-title.js__pr-title"
                    ).text.strip()
                except:
                    pass

                try:
                    new_line["location_details"] = driver.find_element(
                        By.CSS_SELECTOR,
                        ".re__pr-short-description.js__pr-address"
                    ).text.strip()
                except:
                    pass

                # Đọc bảng thông số đặc điểm (giá, diện tích, số phòng, pháp lý, nội thất, hướng, mặt tiền...)
                try:
                    specs = driver.find_elements(
                        By.CLASS_NAME, "re__pr-specs-content-item"
                    )
                    for s in specs:
                        k = s.find_element(
                            By.CLASS_NAME, "re__pr-specs-content-item-title"
                        ).text.strip()
                        v = s.find_element(
                            By.CLASS_NAME, "re__pr-specs-content-item-value"
                        ).text.strip()

                        if k == "Khoảng giá": new_line["price"] = v
                        elif k == "Diện tích": new_line["area"] = v
                        elif k == "Số phòng ngủ": new_line["n_bedrooms"] = v
                        elif k == "Số phòng tắm, vệ sinh": new_line["n_bathrooms"] = v
                        elif k == "Số tầng": new_line["n_floors"] = v
                        elif k == "Pháp lý": new_line["legal"] = v
                        elif k == "Nội thất": new_line["interior"] = v
                        elif k == "Hướng nhà": new_line["facing_direction"] = v
                        elif k == "Hướng ban công": new_line["balcony_direction"] = v
                        elif k == "Mặt tiền": new_line["front_width"] = v
                        elif k == "Đường vào": new_line["front_road_width"] = v
                except:
                    pass

                # Kiểm tra nhãn tin xác thực (1 = có xác thực, 0 = không)
                try:
                    driver.find_element(By.CLASS_NAME, "re__pr-stick-listing-verified")
                    new_line["verified"] = 1
                except:
                    new_line["verified"] = 0

                # Cuộn dần xuống tối đa 8 lần để tải iframe bản đồ rồi tách toạ độ lat/lon
                for _ in range(8):
                    try:
                        map_box = driver.find_element(
                            By.CSS_SELECTOR,
                            ".re__section.re__pr-map.js__section.js__li-other .re__section-body"
                        )
                        iframe = map_box.find_element(By.TAG_NAME, "iframe")
                        src = iframe.get_attribute("data-src") or iframe.get_attribute("src")
                        lat, lon = extract_coordinates(src)
                        new_line["latitude"], new_line["longitude"] = lat, lon
                        break
                    except:
                        driver.execute_script("window.scrollBy(0, 550);")
                        sleep_rand(DELAY_SCROLL)

                # Lấy ngày đăng tin
                try:
                    new_line["date_of_posting"] = driver.find_element(
                        By.CSS_SELECTOR,
                        ".re__pr-short-info.re__pr-config.js__pr-config > :nth-child(1) > .value"
                    ).text
                except:
                    pass

                all_data.append(new_line)
                print(f"  - got item {j+1}/{PAGE_SIZE}")

                # Quay lại trang danh sách để xử lý tin tiếp theo
                driver.back()
                sleep_rand((1.2, 2.5))

            # Ghi toàn bộ tin thu thập được trên trang hiện tại vào file CSV
            if all_data:
                write_rows(all_data)
                print(f"✅ wrote {len(all_data)} rows → {OUTPUT_CSV}")

            sleep_rand((3.0, 8.0))

    finally:
        # Luôn đóng trình duyệt khi kết thúc hoặc gặp lỗi
        driver.quit()
        print("Driver quit.")

if __name__ == "__main__":
    main()
