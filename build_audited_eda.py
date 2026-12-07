"""Build and execute the EDA notebook from the reviewed monthly snapshot.

Run using .venv Python. This script changes the notebook/report only, not data.
"""
from datetime import datetime
from pathlib import Path
import hashlib
import json
import shutil
import sys

import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager

ROOT=Path(__file__).resolve().parent
NOTEBOOK=ROOT/'EDA_and_Data_Visualization/eda_data_visualize.ipynb'
REPORT=ROOT/'reports/eda_review'


def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    files=list((ROOT/'data/raw').glob('*.csv'))+list((ROOT/'data/processed').rglob('*.csv'))
    before={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    cells=[]
    def md(text):
        cells.append(nbformat.v4.new_markdown_cell(text.strip()))
    def code(text):
        cells.append(nbformat.v4.new_code_cell(text.strip()))
    md('''# EDA bất động sản — bản kiểm chứng

Mục tiêu: mô tả dữ liệu, chất lượng, quan hệ giữa thuộc tính và giá rao; liên hệ với sai số mô hình.
Không coi mẫu crawl là mẫu ngẫu nhiên đại diện thị trường. Giá rao chưa phải giá giao dịch.

**Phạm vi:** chất lượng trên canonical đầy đủ; thống kê giá trên dòng đủ giá/diện tích (không âm thầm loại URL xung đột);
quan hệ dùng cho phát triển mô hình và phân tích ngoại lệ trên train T8–10 của phép chia theo tháng.
Phân tích model tháng 11 là đánh giá lặp vì tập này đã được xem trước đó.

**Thời gian:** phân tích bên dưới mô tả nhãn ngày được cung cấp trong dataset,
không chứng minh xu hướng giá thực, thanh khoản, hành vi môi giới hoặc mùa vụ.
Notebook không ghi đè CSV, không fit model và không thay tập đánh giá.''')
    code('''from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents]
          if (p/'data/processed/monthly_fold/canonical_all_cleaned.csv').exists())
sys.path.insert(0,str(ROOT))
from eda_helpers import (NUMERIC_EDA,CATEGORICAL_EDA,missing_mask,missing_summary,
                         missing_by,price_summary,train_outlier_flags)
from project_data import load_analysis_data
OUT=ROOT/'reports/eda_review'
OUT.mkdir(parents=True,exist_ok=True)
pd.set_option('display.max_columns',30)
plt.rcParams.update({'figure.dpi':110,'font.family':'DejaVu Sans'})
def save_figure(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/(name+'.png'),dpi=140,bbox_inches='tight')
    plt.show()
    plt.close(fig)
df=load_analysis_data(ROOT)
initial_property_counts=df.property_type.value_counts(dropna=False).copy()
input_hash=hashlib.sha256((ROOT/'data/processed/monthly_fold/canonical_all_cleaned.csv').read_bytes()).hexdigest()
quality=json.loads((ROOT/'data/processed/quality_report.json').read_text(encoding='utf8'))
assert len(df)==quality['canonical_rows']
assert df.record_id.is_unique
eligible_mask=df.eligible_for_model.astype(str).str.lower().eq('true')
eligible=df.loc[eligible_mask].copy()
eligible['_date']=pd.to_datetime(eligible.posted_date,format='%Y-%m-%d',errors='coerce')
eligible=eligible.loc[eligible['_date'].between('2026-08-01','2026-11-30')].sort_values(['_date','record_id'])
train=pd.read_csv(ROOT/'data/processed/monthly_fold/fold_3/train_full.csv',low_memory=False)
test=pd.read_csv(ROOT/'data/processed/monthly_fold/fold_3/validation_full.csv',low_memory=False)
train['_date']=pd.to_datetime(train.posted_date)
test['_date']=pd.to_datetime(test.posted_date)
priced=df.loc[df.price.gt(0) & df.area.gt(0)].copy()
priced['price_per_m2_million']=priced.price*1000/priced.area
display(Markdown(f'Canonical **{len(df):,} dòng × {df.shape[1]} cột**; trong đó có nhiều cột raw/audit, không phải tất cả đều là feature. '
                 f'Đủ điều kiện mô hình: **{len(eligible):,}**; train T8–10: **{len(train):,}**; test T11 sau tách nhóm: **{len(test):,}**.'))
display(df[['record_id','source','property_type','city_province','area','price']].head(10))''')
    md('''## 1. Nguồn, phạm vi và đơn vị
`price`: tổng giá rao theo **tỷ đồng**; `area`: **m²**; `front_width`: **chiều rộng mặt tiền**, không phải đường vào.
`front_road_width`: chiều rộng đường vào theo tin; `price_per_m2`: **triệu đồng/m²**.
`n_floors` là số tầng được tin mô tả, không được tự hiểu là tầng căn hộ nằm ở.
Các nhãn loại nhà được giữ theo preprocessing: không suy luận Nhà riêng thành Nhà mặt phố chỉ vì địa chỉ chứa “đường”.
Không gộp Biệt thự/liền kề thành Biệt thự khi nguồn chưa phân biệt.
Địa phương là nhãn lịch sử; Muaban kế thừa CSV, đơn vị giá và nguồn cung cấp chưa được xác minh độc lập.''')
    code('''flow=pd.DataFrame([
    {'source':source,**{k:v for k,v in info.items() if k!='sha256'}}
    for source,info in quality['sources'].items()])
display(flow)
display(df.groupby('source').agg(rows=('record_id','size'),
    url_conflicts=('url_conflict','sum'),eligible=('eligible_for_model','sum')))
dictionary=pd.DataFrame([
    ('price','Tổng giá rao','tỷ đồng'),('area','Diện tích theo tin','m²'),
    ('front_width','Mặt tiền','m'),('front_road_width','Đường vào','m'),
    ('n_bedrooms','Phòng ngủ','phòng'),('n_bathrooms','Phòng tắm/WC','phòng'),
    ('n_floors','Số tầng theo tin','tầng'),('posted_date','Ngày đang ghi trong dataset','YYYY-MM-DD')
],columns=['column','meaning','unit'])
display(dictionary)
flow.to_csv(OUT/'source_flow.csv',index=False)
dictionary.to_csv(OUT/'data_dictionary.csv',index=False)''')
    md('''## 2. Dữ liệu thiếu: tính cả “Chưa rõ”
Không chỉ đếm NaN vì preprocessing đã mã hóa một phần thiếu thành nhãn “Chưa rõ”.
“Không nội thất” là thông tin được khai báo, không tính là thiếu. “Khác/chưa phân loại” là nhóm ánh xạ cần rà soát, không mặc định là thiếu.
Các cột raw/audit được giữ để truy vết nhưng không trộn vào heatmap feature.
Khác biệt tỷ lệ thiếu giữa nhóm gợi ý cần xử lý phù hợp; không đủ để xác nhận MNAR/MAR/MCAR.''')
    code('''missing=missing_summary(df)
display(missing.round(2))
missing.to_csv(OUT/'missingness_overall.csv')
by_type=missing_by(df,'property_type')
by_source=missing_by(df,'source')
by_type.to_csv(OUT/'missingness_by_type.csv')
by_source.to_csv(OUT/'missingness_by_source.csv')
display(by_source.round(2))
fig,axes=plt.subplots(1,2,figsize=(17,7))
missing.missing_or_unknown_pct.sort_values().plot.barh(ax=axes[0],color='#277c74')
axes[0].set(xlabel='Thiếu/chưa rõ (%)',title=f'Canonical: {len(df):,} dòng')
heat=by_type[['front_width','n_bedrooms','n_bathrooms','n_floors','interior','legal']].T
im=axes[1].imshow(heat.to_numpy(),vmin=0,vmax=100,cmap='YlGnBu',aspect='auto')
axes[1].set_xticks(range(len(heat.columns)),heat.columns,rotation=40,ha='right')
axes[1].set_yticks(range(len(heat.index)),heat.index)
for i in range(len(heat)):
    for j in range(len(heat.columns)):
        axes[1].text(j,i,f'{heat.iloc[i,j]:.1f}',ha='center',va='center',fontsize=8,
                     color='white' if heat.iloc[i,j]>55 else 'black')
axes[1].set_title('Thiếu/chưa rõ theo loại nhà (%)')
fig.colorbar(im,ax=axes[1],label='%')
save_figure(fig,'01_missingness')
unknown=by_source.loc['muaban','interior']
display(Markdown(f'Nội thất Muaban thiếu/chưa rõ **{unknown:.1f}%**. '
    'Điền thiếu giúp model tính toán nhưng không khôi phục thông tin thật.'))''')
    md('''## 3. Thống kê và phân phối biến số
Không thay giá trị 0 hợp lệ thành NaN khi tính thống kê. Giá/diện tích dương là điều kiện riêng cho phân tích giá/m².
Mọi số dưới đây được tính từ dataset hiện tại; không chép lại thống kê cũ.
Log1p giúp nhìn phần thân phân phối; không chứng minh dữ liệu trở thành phân phối chuẩn.''')
    code('''stats=df[NUMERIC_EDA].describe(percentiles=[.25,.5,.75,.95,.99]).T
display(stats)
stats.to_csv(OUT/'numeric_summary.csv')
fig,axes=plt.subplots(3,2,figsize=(13,12))
for row,col in enumerate(['price','area','front_width']):
    values=df[col].dropna()
    axes[row,0].hist(values,bins=55,color='#277c74')
    axes[row,1].hist(np.log1p(values[values.ge(0)]),bins=45,color='#bb6259')
    unit={'price':'tỷ đồng','area':'m²','front_width':'m'}[col]
    axes[row,0].set(title=f'{col}: thang gốc (n={len(values):,})',xlabel=unit,ylabel='Số tin')
    axes[row,1].set(title=f'{col}: log1p',xlabel=f'log1p({col})',ylabel='Số tin')
save_figure(fig,'02_distributions')
display(Markdown(f'Giá canonical có số: **{df.price.notna().sum():,}**; '
    f'trung bình **{df.price.mean():.2f} tỷ**, trung vị **{df.price.median():.2f} tỷ**, '
    f'max **{df.price.max():.2f} tỷ**. Giá lớn là ứng viên kiểm tra, không tự động là lỗi.'))''')
    code('''fig,axes=plt.subplots(1,3,figsize=(15,4))
for ax,col in zip(axes,['n_bedrooms','n_bathrooms','n_floors']):
    counts=df[col].value_counts(dropna=False).sort_index()
    # Keep full table; plot first 15 count values, with omitted mass stated.
    full=df[col].dropna().value_counts().sort_index()
    shown=full.iloc[:15]
    shown.plot.bar(ax=ax,color='#277c74')
    ax.set(title=f'{col} — ngoài biểu đồ: {int(full.iloc[15:].sum())} tin',xlabel='Giá trị theo tin',ylabel='Số tin')
    display(counts.rename(col).to_frame())
save_figure(fig,'03_rooms_floors')''')
    md('''## 4. Cơ cấu mẫu và khác biệt giữa nguồn
Số tin không bằng số tài sản khác nhau hoặc số giao dịch. Tỷ trọng trong mẫu crawl không được suy rộng thành thị phần.
Giữ đầy đủ sáu nhãn loại nhà; không loại địa phương vì có giá cực đoan.''')
    code('''type_counts=df.property_type.value_counts().rename_axis('property_type').reset_index(name='rows')
city_counts=df.city_province.fillna('Chưa rõ').value_counts().rename_axis('city').reset_index(name='rows')
district_counts=df.groupby(['city_province','district'],dropna=False).size().rename('rows').sort_values(ascending=False)
display(type_counts)
display(district_counts.head(15).to_frame())
display(pd.crosstab(df.source,df.property_type))
fig,axes=plt.subplots(1,2,figsize=(15,5))
axes[0].barh(type_counts.property_type,type_counts.rows,color='#277c74')
axes[0].set(title='Cơ cấu loại nhà — canonical',xlabel='Số tin')
axes[1].barh(city_counts.city.head(10),city_counts.rows.head(10),color='#bb6259')
axes[1].set(title='10 địa phương nhiều mẫu nhất',xlabel='Số tin')
save_figure(fig,'04_sample_composition')
type_counts.to_csv(OUT/'property_counts.csv',index=False)
source_prices=price_summary(priced,['source','property_type'])
display(source_prices.round(2))
source_prices.to_csv(OUT/'price_by_source_type.csv',index=False)''')
    md('''## 5. Giá theo loại nhà, pháp lý và nội thất
Mẫu phân tích giá: các dòng có giá/diện tích dương; bao gồm cả dòng đang cách ly khỏi model nếu vẫn đủ giá.
Dùng median, IQR và số mẫu; không diễn giải khác biệt nhóm thành “pháp lý/nội thất làm tăng giá X%”.
Các nhóm có thể khác đồng thời vị trí, diện tích, loại nhà và nguồn.''')
    code('''by_type_price=price_summary(priced,['property_type'])
display(by_type_price.round(2))
by_type_price.to_csv(OUT/'price_by_type.csv',index=False)
fig,ax=plt.subplots(figsize=(11,5))
groups=[g.price.to_numpy() for _,g in priced.groupby('property_type')]
labels=[name for name,_ in priced.groupby('property_type')]
ax.boxplot(groups,tick_labels=labels,showfliers=True)
ax.set_yscale('log')
ax.set(ylabel='Giá rao (tỷ đồng), trục log',title=f'Phân phối giá theo loại nhà (n={len(priced):,})')
ax.tick_params(axis='x',rotation=20)
save_figure(fig,'05_price_by_type')
for col in ['legal','interior']:
    summary=price_summary(priced,[col])
    display(summary.round(2))
    summary.to_csv(OUT/f'price_by_{col}.csv',index=False)
    display(df[col].fillna('Chưa rõ').value_counts().to_frame('rows'))''')
    md('''## 6. Vị trí và giá/m²: chỉ so nhóm có đủ mẫu
Giá/m² là tổng giá/diện tích được báo trong tin; diện tích sử dụng và diện tích đất có thể khác ý nghĩa giữa loại nhà.
Không gộp tất cả loại nhà để kết luận một địa phương “rẻ/đắt nhất”. Dùng từng loại nhà, median và n≥30.
Đây là tiêu chí độ hỗ trợ mẫu, không phải lọc outlier theo giá.''')
    code('''location_prices=price_summary(priced,['property_type','city_province'],min_count=30)
display(location_prices.sort_values(['property_type','median_price_per_m2_million'],ascending=[True,False]).round(2))
location_prices.to_csv(OUT/'location_price_supported.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(15,5))
for ax,label in zip(axes,['Chung cư','Nhà riêng']):
    sub=location_prices[location_prices.property_type.eq(label)].nlargest(8,'median_price_per_m2_million')
    ax.barh(sub.city_province,sub.median_price_per_m2_million,color='#277c74')
    if not sub.empty:
        ax.set_xlim(0,sub.median_price_per_m2_million.max()*1.22)
    ax.set(title=f'{label}: median giá/m², mỗi nhóm n≥30',xlabel='triệu đồng/m²')
    for i,(_,r) in enumerate(sub.iterrows()):
        ax.text(r.median_price_per_m2_million,i,f' n={int(r.n_priced)}',va='center',fontsize=8)
save_figure(fig,'06_location_price')''')
    md('''## 7. Quan hệ giữa thuộc tính và giá — chỉ trên train
Sử dụng train T8–10 của phép chia tháng để khảo sát phục vụ mô hình. Loại giá/m² và log giá khỏi heatmap predictor–target
vì chúng suy ra trực tiếp từ mục tiêu. Tương quan Pearson/Spearman không chứng minh nhân quả;
mỗi cặp có số quan sát khác nhau do thiếu dữ liệu.''')
    code('''corr_cols=['price','area','front_width','n_bedrooms','n_bathrooms','n_floors']
pearson=train[corr_cols].corr(method='pearson')
spearman=train[corr_cols].corr(method='spearman')
pair_counts=train[corr_cols].notna().astype(int).T.dot(train[corr_cols].notna().astype(int))
display(pearson.round(3));display(spearman.round(3));display(pair_counts)
pearson.to_csv(OUT/'train_pearson.csv');spearman.to_csv(OUT/'train_spearman.csv')
pair_counts.to_csv(OUT/'train_correlation_counts.csv')
fig,axes=plt.subplots(1,2,figsize=(13,6))
for ax,table,title in [(axes[0],pearson,'Pearson'),(axes[1],spearman,'Spearman')]:
    im=ax.imshow(table,vmin=-1,vmax=1,cmap='RdBu_r')
    ax.set_xticks(range(len(table)),table.columns,rotation=45,ha='right')
    ax.set_yticks(range(len(table)),table.index);ax.set_title(f'{title} — train n={len(train):,}')
    for i in range(len(table)):
        for j in range(len(table)):
            ax.text(j,i,f'{table.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8,
                    color='white' if abs(table.iloc[i,j])>.65 else 'black')
fig.colorbar(im,ax=axes[-1],label='Correlation')
save_figure(fig,'07_train_correlations')
sample=train.sample(min(2500,len(train)),random_state=42)
fig,axes=plt.subplots(1,2,figsize=(13,5))
for ax,col in zip(axes,['area','n_bedrooms']):
    ax.scatter(sample[col],sample.price,s=7,alpha=.3,color='#277c74')
    ax.set(xlabel=col,ylabel='Giá (tỷ đồng)',title=f'Train sample: price vs {col}')
    ax.set_yscale('log')
axes[0].set_xscale('log')
save_figure(fig,'08_train_relationships')
display(Markdown(f'Train: Pearson diện tích–giá **{pearson.loc["price","area"]:.3f}**, '
                 f'Spearman **{spearman.loc["price","area"]:.3f}**. '
                 'Khác biệt giữa hai hệ số gợi ý xem xét phân phối và ngoại lệ; chưa tự xác nhận dạng quan hệ.'))''')
    md('''## 8. Ngoại lệ: gắn cờ, không tùy tiện xóa
Giữ nguyên canonical và test. Biểu đồ so sánh dưới đây chỉ minh họa độ nhạy của phân phối trên **train**.
Ngưỡng 3×IQR được tính trên log1p giá, diện tích và giá/m² theo từng loại nhà có n≥30.
Giá trị bị gắn cờ có thể là tài sản thật; không tự động coi là lỗi và không áp dụng bộ lọc này cho model đang phục vụ.''')
    code('''flags,fences=train_outlier_flags(train)
review=train.loc[flags,['record_id','property_type','price','area','raw__price','raw__area']].copy()
display(review.head(20))
review.to_csv(OUT/'train_outlier_candidates.csv',index=False)
fences.to_csv(OUT/'train_outlier_fences.csv',index=False)
display(Markdown(f'Canonical có **{int(df.review_extreme.sum())}** tin gắn cờ quy tắc giá >500 tỷ hoặc diện tích <10/>1500 m². '
    f'Quy tắc IQR minh họa trên train gắn cờ **{int(flags.sum())}/{len(train)}** tin; hai bộ cờ khác mục đích và không cộng trực tiếp.'))
fig,axes=plt.subplots(1,2,figsize=(12,4))
for ax,values,title in [(axes[0],train.price,'Toàn bộ train'),
                         (axes[1],train.loc[~flags,'price'],'Train không gồm điểm gắn cờ — chỉ minh họa')]:
    ax.hist(np.log1p(values),bins=40,color='#277c74')
    ax.set(title=f'{title} (n={len(values):,})',xlabel='log1p(price tỷ đồng)',ylabel='Số tin')
save_figure(fig,'09_outlier_sensitivity')
display(df.loc[df.url_conflict,['record_id','source','url','price','area']].head(12))''')
    md('''## 9. Thời gian: mô tả nhãn ngày được cung cấp
Không gọi các biểu đồ này là bằng chứng thị trường tăng/giảm, thanh khoản hoặc mùa vụ.
Chưa có chuỗi snapshot cùng một tài sản để chứng minh mức thay đổi giá theo tháng.
Ngay cả với ngày thật, chênh lệch cơ cấu nguồn/loại nhà/diện tích cũng có thể đổi median.
Tháng 11 chỉ có ngày đến 25/11 trong dataset; không so tổng số tin như các tháng có độ bao phủ giống nhau.''')
    code('''dates=pd.to_datetime(df.posted_date,format='%Y-%m-%d',errors='coerce')
temporal=df.assign(date_label=dates,month_label=dates.dt.to_period('M').astype('string'))
monthly=temporal.groupby('month_label',dropna=False).agg(
    rows=('record_id','size'),priced_rows=('price','count'),median_price=('price','median'),
    first_date=('date_label','min'),last_date=('date_label','max'))
monthly['share_pct']=monthly.rows/len(df)*100
display(monthly);monthly.to_csv(OUT/'monthly_label_summary.csv')
composition=pd.crosstab(temporal.month_label,temporal.property_type,normalize='index').mul(100)
display(composition.round(2));composition.to_csv(OUT/'monthly_type_composition_pct.csv')
weekly=temporal.dropna(subset=['date_label']).set_index('date_label').resample('W-MON',closed='left',label='left').size()
fig,axes=plt.subplots(1,2,figsize=(14,4))
monthly.rows.plot.bar(ax=axes[0],color='#277c74')
axes[0].set(title='Số bản ghi theo nhãn tháng',xlabel='Nhãn tháng',ylabel='Số bản ghi')
axes[1].plot(weekly.index,weekly.values,marker='o',color='#bb6259')
axes[1].set(title='Số bản ghi theo nhãn tuần',xlabel='Ngày bắt đầu tuần',ylabel='Số bản ghi')
fig.autofmt_xdate();save_figure(fig,'10_time_label_counts')
trend=price_summary(temporal,['month_label','property_type'])
trend.to_csv(OUT/'monthly_type_prices.csv',index=False)
display(trend[['month_label','property_type','n_priced','median_price_billion','median_price_per_m2_million']].round(2))
fig,ax=plt.subplots(figsize=(12,5))
for label,g in trend.groupby('property_type'):
    ax.plot(g.month_label,g.median_price_billion,marker='o',label=label)
ax.set(title='Giá trung vị theo loại nhà và nhãn tháng — không phải chỉ số thị trường',
       xlabel='Nhãn tháng',ylabel='tỷ đồng')
ax.legend(fontsize=8);save_figure(fig,'11_time_label_prices')
dow=dates.dt.day_name().value_counts().reindex(['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'],fill_value=0)
display(dow.to_frame('rows'))
fig,ax=plt.subplots(figsize=(10,4));dow.plot.bar(ax=ax,color='#277c74')
ax.set(title='Phân bố nhãn ngày trong tuần — không suy luận hành vi môi giới',ylabel='Số bản ghi')
save_figure(fig,'12_weekday_labels')''')
    md('''## 10. Liên hệ với đánh giá mô hình — phần riêng với EDA đầu vào
Chỉ số tháng 11 lấy từ dự đoán đã lưu của mô hình được chọn bằng validation và đang chạy trên Streamlit, không dùng dự đoán trên train.
Các so sánh ở đây mô tả lỗi, không được dùng để tuyên bố test chưa từng được xem.
R² không phải tỷ lệ chính xác; số mẫu nhỏ làm kết quả theo nhóm kém chắc chắn.''')
    code('''metadata=json.loads((ROOT/'modelling/metadata.json').read_text(encoding='utf-8'))
selected=metadata['name']
model_metrics=pd.read_csv(ROOT/'reports/metrics.csv')
display(model_metrics)
predictions=pd.read_csv(ROOT/'reports/test_predictions.csv')
assert predictions.record_id.tolist()==test.record_id.tolist()
np.testing.assert_allclose(predictions.actual_price,test.price)
predictions['absolute_error']=(predictions.actual_price-predictions[selected]).abs()
segments=pd.read_csv(ROOT/'reports/segment_errors.csv')
segments=segments[segments.dimension.eq('property_type')].copy()
display(segments.round(3))
segments.to_csv(OUT/'selected_model_segments.csv',index=False)
display(predictions.nlargest(15,'absolute_error')[['record_id','actual_price',selected,'absolute_error']])
fig,axes=plt.subplots(1,2,figsize=(14,5))
axes[0].barh(segments.segment,segments.mae_billion,color='#277c74')
axes[0].set(xlabel='MAE (tỷ đồng)',title=f'Sai số tháng 11: {selected}')
axes[1].scatter(predictions[selected],predictions[selected]-predictions.actual_price,s=9,alpha=.3,color='#bb6259')
axes[1].axhline(0,color='black',linestyle='--')
axes[1].set(xlabel='Dự đoán (tỷ đồng)',ylabel='Dự đoán - thực tế (tỷ đồng)',title='Residuals trên toàn bộ test T11')
save_figure(fig,'13_model_errors')''')
    code('''assert len(df)==quality['canonical_rows']
assert df.record_id.is_unique
assert len(priced)==int((df.price.gt(0)&df.area.gt(0)).sum())
pd.testing.assert_series_equal(df.property_type.value_counts(dropna=False),initial_property_counts)
assert not set(train.candidate_group_id)&set(test.candidate_group_id)
assert train['_date'].max()<test['_date'].min()
assert hashlib.sha256((ROOT/'data/processed/monthly_fold/canonical_all_cleaned.csv').read_bytes()).hexdigest()==input_hash
checks={'canonical_rows':len(df),'canonical_columns':df.shape[1],'priced_rows':len(priced),
        'model_eligible_rows':len(eligible),'train_rows':len(train),'test_rows':len(test),
        'dataset_sha256':input_hash,'canonical_unchanged':True,'no_silent_geographic_deletion':True,
        'no_property_reclassification':True,'train_test_groups_disjoint':True}
(OUT/'notebook_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf8')
display(checks)''')
    nb=nbformat.v4.new_notebook(cells=cells,metadata={
        'kernelspec':{'display_name':'Python (project .venv)','language':'python','name':'project-eda'},
        'language_info':{'name':'python','version':sys.version.split()[0]}})
    nbformat.validate(nb)
    # Local, project-owned kernel spec avoids relying on another Python install.
    specdir=REPORT/'kernel_spec';specdir.mkdir(exist_ok=True)
    (specdir/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
        display_name='Python (project .venv)',language='python',
        env={'IPYTHONDIR':str(REPORT/'ipython'),'JUPYTER_RUNTIME_DIR':str(REPORT/'jupyter_runtime')})),encoding='utf8')
    ksm=KernelSpecManager(kernel_dirs=[str(REPORT/'kernels')])
    ksm.install_kernel_spec(str(specdir),kernel_name='project-eda',prefix=str(REPORT/'kernel_runtime'))
    ksm.kernel_dirs.insert(0,str(REPORT/'kernel_runtime/share/jupyter/kernels'))
    from jupyter_client import KernelManager
    km=KernelManager(kernel_name='project-eda',kernel_spec_manager=ksm)
    nbformat.write(nb,NOTEBOOK)
    client=NotebookClient(nb,timeout=240,resources={'metadata':{'path':str(ROOT)}},km=km)
    try:
        client.execute()
    finally:
        nbformat.write(nb,NOTEBOOK)
    assert before=={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    outputs=[o for c in nb.cells if c.cell_type=='code' for o in c.get('outputs',[])]
    errors=[o for o in outputs if o.output_type=='error']
    assert not errors,errors
    print('EXECUTED',NOTEBOOK)
    print('CODE CELLS',sum(c.cell_type=='code' for c in nb.cells),'PNG FIGURES',len(list(REPORT.glob('*.png'))))
    print('DATA FILES UNCHANGED',len(before))
    build_model_report(ksm)


def build_model_report(ksm):
    """Keep the modeling notebook a live view of the canonical reports."""
    from jupyter_client import KernelManager
    nb = nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell('''# Temporal model comparison

Train T8 -> validate T9; train T8–9 -> validate T10; train T8–10 -> test T11.
Candidate groups are disjoint across each boundary. Internal KNN/target encodings
and blend fitting use GroupKFold OOF within training. Candidate grouping is heuristic.

The selected model minimizes mean **full-scope MAE on folds 1 and 2** across
baseline, Ridge, RF, seven advanced components and their blend. Different core and
advanced feature sets are labeled explicitly. This is a temporal test repeatedly
inspected during development, not an untouched external validation dataset.

All price errors below use billion VND. IQR reference rows use true-price filtering
and are post-hoc only. They cannot represent full-market prediction accuracy.'''),
        nbformat.v4.new_code_cell('''from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'reports/metrics.csv').exists())
metadata=json.loads((ROOT/'modelling/metadata.json').read_text(encoding='utf-8'))
print('Serving model:', metadata['name'])
display(pd.read_csv(ROOT/'reports/metrics.csv'))'''),
        nbformat.v4.new_code_cell("display(pd.read_csv(ROOT/'reports/monthly_fold_scope_summary.csv'))"),
        nbformat.v4.new_code_cell("display(pd.read_csv(ROOT/'reports/segment_errors.csv'))\ndisplay(pd.read_csv(ROOT/'reports/largest_errors.csv').head(15))"),
        nbformat.v4.new_code_cell("display(Image(filename=str(ROOT/'reports/test_diagnostics.png')))\ndisplay(json.loads((ROOT/'reports/artifact_parity.json').read_text(encoding='utf-8')))"),
    ], metadata={'kernelspec':{'display_name':'Python (project .venv)',
                              'language':'python','name':'project-eda'}})
    path=ROOT/'modelling/advanced_ensemble_pipeline.ipynb'
    manager=KernelManager(kernel_name='project-eda',kernel_spec_manager=ksm)
    NotebookClient(nb,timeout=180,resources={'metadata':{'path':str(ROOT)}},km=manager).execute()
    nbformat.write(nb,path)
    print('EXECUTED',path)


if __name__=='__main__':
    main()
