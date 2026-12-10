# Decision file — template

Mỗi thay đổi đo đạc / quyết định kỹ thuật quan trọng = 1 file ở thư mục này,
đặt tên `YYYY-MM-DD-<tên-vắn-tắt>.md`, theo mẫu 10 dòng:

```markdown
# <Tiêu đề vắn>

**Ngày:** YYYY-MM-DD · **Người:** <tên>

## Điều gì
<Một câu mô tả thay đổi / thí nghiệm>

## Đo bằng gì
<Tool/metric/gate; số liệu chính>

## Kết quả
<Số liệu, bảng ngắn nếu cần>

## Quyết định
<Nhận hay loại; bước kế>

## Phương án bị loại
<Những gì đã thử và vì sao không>
```

Quy tắc: warn-only qua hookify — commit code không kèm decision file sẽ nhận cảnh báo,
không bị chặn.
