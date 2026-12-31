import { loadLocales } from "@klinecharts/pro";
import { registerLocale } from "klinecharts";
import type { StudioLanguage } from "../i18n";

// Chart libraries maintain their own dictionaries.
registerLocale("vi-VN", {
  time: "Thời gian: ", open: "Mở: ", high: "Cao: ", low: "Thấp: ",
  close: "Đóng: ", volume: "Khối lượng: ", turnover: "Giá trị: ", change: "Thay đổi: ",
});

loadLocales("vi-VN", {
  indicator: "Chỉ báo", main_indicator: "Chỉ báo chính", sub_indicator: "Chỉ báo phụ",
  setting: "Cài đặt", timezone: "Múi giờ", screenshot: "Chụp màn hình",
  full_screen: "Toàn màn hình", exit_full_screen: "Thoát toàn màn hình",
  save: "Lưu", confirm: "Xác nhận", cancel: "Hủy",
  ma: "MA", ema: "EMA", sma: "SMA", boll: "Bollinger", bbi: "BBI", sar: "SAR",
  vol: "Khối lượng", macd: "MACD", kdj: "KDJ", rsi: "RSI", bias: "BIAS",
  brar: "BRAR", cci: "CCI", dmi: "DMI", cr: "CR", psy: "PSY", dma: "DMA",
  trix: "TRIX", obv: "OBV", vr: "VR", wr: "WR", mtm: "MTM", emv: "EMV",
  roc: "ROC", pvt: "PVT", ao: "AO",
  utc: "UTC", honolulu: "Honolulu", juneau: "Juneau", los_angeles: "Los Angeles",
  chicago: "Chicago", toronto: "Toronto", sao_paulo: "São Paulo", london: "London",
  berlin: "Berlin", bahrain: "Bahrain", dubai: "Dubai", ashkhabad: "Ashkhabad",
  almaty: "Almaty", bangkok: "Bangkok", shanghai: "Thượng Hải", tokyo: "Tokyo",
  sydney: "Sydney", norfolk: "Norfolk",
  horizontal_straight_line: "Đường ngang", horizontal_ray_line: "Tia ngang",
  horizontal_segment: "Đoạn ngang", vertical_straight_line: "Đường dọc",
  vertical_ray_line: "Tia dọc", vertical_segment: "Đoạn dọc", straight_line: "Đường thẳng",
  ray_line: "Tia", segment: "Đoạn thẳng", arrow: "Mũi tên", price_line: "Đường giá",
  price_channel_line: "Kênh giá", parallel_straight_line: "Đường song song",
  fibonacci_line: "Đường Fibonacci", fibonacci_segment: "Đoạn Fibonacci",
  fibonacci_circle: "Đường tròn Fibonacci", fibonacci_spiral: "Xoắn ốc Fibonacci",
  fibonacci_speed_resistance_fan: "Quạt kháng cự Fibonacci",
  fibonacci_extension: "Mở rộng Fibonacci", gann_box: "Hộp Gann",
  rect: "Hình chữ nhật", parallelogram: "Hình bình hành", circle: "Hình tròn",
  triangle: "Tam giác", three_waves: "Ba sóng", five_waves: "Năm sóng",
  eight_waves: "Tám sóng", any_waves: "Sóng tùy ý", abcd: "ABCD", xabcd: "XABCD",
  weak_magnet: "Hút yếu", strong_magnet: "Hút mạnh",
});

export function chartLocale(language: StudioLanguage): string {
  return language === "vi" ? "vi-VN" : "en-US";
}
