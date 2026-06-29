import sys
import numpy as np
from scipy import signal as sig
from scipy.io import wavfile
import pyqtgraph as pg
from PyQt5 import QtWidgets, QtCore, QtGui

# ── Signal generation functions ──────────────────────────────────────────

def generate_cw(fs, fc, duration):
    t = np.arange(0, duration, 1 / fs)
    return np.sin(2 * np.pi * fc * t)

def generate_lfm(fs, fc, bw, duration):
    t = np.arange(0, duration, 1 / fs)
    f0 = fc - bw / 2
    f1 = fc + bw / 2
    k = (f1 - f0) / duration
    phase = 2 * np.pi * (f0 * t + 0.5 * k * t ** 2)
    return np.sin(phase)

def generate_hfm(fs, fc, bw, duration):
    t = np.arange(0, duration, 1 / fs)
    f_start = fc - bw / 2
    f_end = fc + bw / 2
    if f_start <= 0:
        f_start = 100
    if f_end <= 0:
        f_end = f_start + 100
    if abs(f_end - f_start) < 1:
        f_end = f_start + 100
    beta = (f_start / f_end - 1) / duration
    alpha = f_start / beta
    phase = 2 * np.pi * alpha * np.log(1 + beta * t)
    return np.sin(phase)

def generate_psk(fs, fc, bw, duration, order):
    symbol_rate = bw
    sps = int(fs / symbol_rate)
    if sps < 2:
        sps = 2
    nsym = int(duration * symbol_rate)
    if nsym < 1:
        nsym = 1
    symbols = np.random.randint(0, order, nsym)
    phases = 2 * np.pi * symbols / order
    t_sym = np.arange(0, 1 / symbol_rate, 1 / fs)
    pulse = np.ones(len(t_sym))
    signal = np.zeros(0)
    for sym in range(nsym):
        segment = pulse * np.sin(2 * np.pi * fc * t_sym + phases[sym])
        signal = np.concatenate([signal, segment])
    return signal[:int(fs * duration)]

def generate_fsk(fs, fc, bw, duration, order):
    symbol_rate = bw / order
    sps = int(fs / symbol_rate)
    if sps < 2:
        sps = 2
    nsym = int(duration * symbol_rate)
    if nsym < 1:
        nsym = 1
    symbols = np.random.randint(0, order, nsym)
    df = bw / order
    freqs = fc - bw / 2 + df / 2 + np.arange(order) * df
    t_sym = np.arange(0, 1 / symbol_rate, 1 / fs)
    signal = np.zeros(0)
    for sym in range(nsym):
        freq = freqs[symbols[sym]]
        segment = np.sin(2 * np.pi * freq * t_sym)
        signal = np.concatenate([signal, segment])
    return signal[:int(fs * duration)]

def generate_dsss(fs, fc, bw, duration):
    code_len = 7
    spreading_code = np.array([1, 1, 1, -1, -1, 1, -1])
    chip_rate = bw
    chips_per_sample = int(fs / chip_rate)
    if chips_per_sample < 2:
        chips_per_sample = 2
    code_chips = np.repeat(spreading_code, chips_per_sample)
    nchips_total = int(duration * chip_rate)
    ncode_repeats = int(nchips_total / code_len) + 1
    full_code = np.tile(code_chips, ncode_repeats)
    symbols = np.sign(np.random.randn(ncode_repeats))
    chip_signal = np.zeros(nchips_total * chips_per_sample)
    for i in range(min(ncode_repeats, len(symbols))):
        start = i * code_len * chips_per_sample
        end = start + code_len * chips_per_sample
        if end > len(chip_signal):
            end = len(chip_signal)
        seg_len = end - start
        chip_signal[start:end] = symbols[i] * full_code[:seg_len]
    t = np.arange(len(chip_signal)) / fs
    signal = chip_signal * np.sin(2 * np.pi * fc * t)
    return signal[:int(fs * duration)]

def generate_ofdm(fs, fc, bw, duration):
    n_carriers = 64
    cp_ratio = 0.25
    symbol_duration = n_carriers / bw
    cp_len = int(cp_ratio * n_carriers)
    total_sym_len = n_carriers + cp_len
    nsyms = int(duration / (total_sym_len / fs))
    if nsyms < 1:
        nsyms = 1
    signal = np.zeros(0)
    df = bw / n_carriers
    f0 = fc - bw / 2 + df / 2
    for s in range(nsyms):
        data = 2 * np.random.randint(0, 2, n_carriers) - 1 + 1j * (2 * np.random.randint(0, 2, n_carriers) - 1)
        ofdm_sym = np.fft.ifft(data, n=n_carriers)
        ofdm_full = np.concatenate([ofdm_sym[-cp_len:], ofdm_sym])
        t_sym = np.arange(len(ofdm_full)) / fs
        carrier = np.exp(2j * np.pi * f0 * t_sym)
        segment = np.real(ofdm_full * carrier)
        signal = np.concatenate([signal, segment])
    return signal[:int(fs * duration)]

def generate_qam(fs, fc, bw, duration, order):
    side = int(np.sqrt(order))
    if side * side != order:
        side = 4
    symbol_rate = bw / side
    sps = int(fs / symbol_rate)
    if sps < 2:
        sps = 2
    nsym = int(duration * symbol_rate)
    if nsym < 1:
        nsym = 1
    symbols_i = 2 * np.random.randint(0, side, nsym) - (side - 1)
    symbols_q = 2 * np.random.randint(0, side, nsym) - (side - 1)
    symbols = symbols_i + 1j * symbols_q
    symbols = symbols / np.sqrt((side ** 2 - 1) * 2 / 3)
    t_sym = np.arange(0, 1 / symbol_rate, 1 / fs)
    pulse = np.ones(len(t_sym))
    baseband = np.zeros(0, dtype=complex)
    for sym in range(nsym):
        segment = pulse * symbols[sym]
        baseband = np.concatenate([baseband, segment])
    baseband = baseband[:int(fs * duration)]
    t = np.arange(len(baseband)) / fs
    signal = np.real(baseband * np.exp(2j * np.pi * fc * t))
    return signal

def generate_signal(sig_type, fs, fc, bw, duration, order, num_signals, rep_period):
    """Generate a complete signal segment with repetitions."""
    total_samples = int(fs * duration)
    output = np.zeros(total_samples)
    sig_len = int(fs * (duration / max(num_signals, 1)))
    if num_signals > 1:
        single_dur = duration / max(num_signals, 1)
    else:
        single_dur = duration

    for n in range(num_signals):
        start_sample = int(n * rep_period * fs) if rep_period > 0 else n * int(fs * single_dur)
        gen_func = {
            'CW':   lambda: generate_cw(fs, fc, single_dur),
            'LFM':  lambda: generate_lfm(fs, fc, bw, single_dur),
            'HFM':  lambda: generate_hfm(fs, fc, bw, single_dur),
            'PSK':  lambda: generate_psk(fs, fc, bw, single_dur, order),
            'FSK':  lambda: generate_fsk(fs, fc, bw, single_dur, order),
            'DSSS': lambda: generate_dsss(fs, fc, bw, single_dur),
            'OFDM': lambda: generate_ofdm(fs, fc, bw, single_dur),
            'QAM':  lambda: generate_qam(fs, fc, bw, single_dur, order),
        }
        s = gen_func[sig_type]()
        end_sample = min(start_sample + len(s), total_samples)
        seg_len = end_sample - start_sample
        if seg_len > 0:
            output[start_sample:end_sample] += s[:seg_len]

    return output

# ── Main GUI ─────────────────────────────────────────────────────────────

ORDER_OPTIONS = {2: '2', 4: '4', 8: '8', 16: '16'}
SIG_TYPES = ['CW', 'LFM', 'HFM', 'PSK', 'FSK', 'DSSS', 'OFDM', 'QAM']
NEEDS_ORDER = {'PSK', 'FSK', 'QAM'}

class NumberEdit(QtWidgets.QLineEdit):
    def __init__(self, default='', tip=''):
        super().__init__(str(default))
        self.setFixedWidth(85)
        if tip:
            self.setToolTip(tip)

    def value(self):
        try:
            return float(self.text())
        except ValueError:
            return 0.0

class SegmentRow(QtWidgets.QWidget):
    """A row of controls for one signal segment."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(4)

        layout.addWidget(QtWidgets.QLabel('类型'))
        self.sig_type = QtWidgets.QComboBox()
        self.sig_type.addItems(SIG_TYPES)
        self.sig_type.setFixedWidth(65)
        layout.addWidget(self.sig_type)

        layout.addWidget(QtWidgets.QLabel('阶数'))
        self.order_combo = QtWidgets.QComboBox()
        self.order_combo.addItems(list(ORDER_OPTIONS.values()))
        self.order_combo.setFixedWidth(48)
        layout.addWidget(self.order_combo)

        layout.addWidget(QtWidgets.QLabel('中心频率(Hz)'))
        self.fc_edit = NumberEdit('10000', '中心频率 Hz')
        layout.addWidget(self.fc_edit)

        layout.addWidget(QtWidgets.QLabel('带宽(Hz)'))
        self.bw_edit = NumberEdit('4000', '带宽 Hz')
        layout.addWidget(self.bw_edit)

        layout.addWidget(QtWidgets.QLabel('时长(s)'))
        self.dur_edit = NumberEdit('1.0', '时长 秒')
        layout.addWidget(self.dur_edit)

        layout.addWidget(QtWidgets.QLabel('个数'))
        self.num_edit = NumberEdit('1', '信号个数')
        layout.addWidget(self.num_edit)

        layout.addWidget(QtWidgets.QLabel('重复周期(s)'))
        self.rep_edit = NumberEdit('0', '重复周期秒 (0=连续)')
        layout.addWidget(self.rep_edit)

        layout.addWidget(QtWidgets.QLabel('间隔(s)'))
        self.gap_edit = NumberEdit('0', '与上一段的间隔秒(首段忽略)')
        layout.addWidget(self.gap_edit)

        self.remove_btn = QtWidgets.QPushButton('×')
        self.remove_btn.setFixedSize(28, 28)
        self.remove_btn.clicked.connect(self.remove_self)
        layout.addWidget(self.remove_btn)

        self.sig_type.currentTextChanged.connect(self._update_order_state)
        self._update_order_state(self.sig_type.currentText())

    def _update_order_state(self, sig_type):
        enable = sig_type in NEEDS_ORDER
        self.order_combo.setEnabled(enable)

    def remove_self(self):
        parent_table = None
        w = self.parent()
        while w:
            if isinstance(w, SegmentTable):
                parent_table = w
                break
            w = w.parent()
        if parent_table:
            parent_table.remove_row(self)

    def get_params(self):
        return {
            'type': self.sig_type.currentText(),
            'order': int(self.order_combo.currentText()) if self.sig_type.currentText() in NEEDS_ORDER else 2,
            'fc': self.fc_edit.value(),
            'bw': self.bw_edit.value(),
            'duration': self.dur_edit.value(),
            'num_signals': max(1, int(self.num_edit.value())),
            'rep_period': self.rep_edit.value(),
            'gap_before': self.gap_edit.value(),
        }


class SegmentTable(QtWidgets.QWidget):
    """Container for multiple segment rows."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.layout = QtWidgets.QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(2)
        self.rows = []

        btn_layout = QtWidgets.QHBoxLayout()
        self.add_btn = QtWidgets.QPushButton('+ 添加信号段')
        self.add_btn.clicked.connect(self.add_row)
        btn_layout.addWidget(self.add_btn)

        self.clear_btn = QtWidgets.QPushButton('清空')
        self.clear_btn.clicked.connect(self.clear_rows)
        btn_layout.addWidget(self.clear_btn)
        btn_layout.addStretch()
        self.layout.addLayout(btn_layout)

        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll_content = QtWidgets.QWidget()
        self.scroll_layout = QtWidgets.QVBoxLayout(self.scroll_content)
        self.scroll_layout.setContentsMargins(0, 0, 0, 0)
        self.scroll_layout.setSpacing(2)
        self.scroll_layout.addStretch()
        self.scroll.setWidget(self.scroll_content)
        self.scroll.setMaximumHeight(220)
        self.layout.addWidget(self.scroll)

        self.add_row()

    def add_row(self):
        row = SegmentRow(self)
        self.rows.append(row)
        idx = self.scroll_layout.count() - 1
        self.scroll_layout.insertWidget(idx if idx >= 0 else 0, row)

    def remove_row(self, row):
        if len(self.rows) <= 1:
            return
        self.rows.remove(row)
        self.scroll_layout.removeWidget(row)
        row.deleteLater()

    def clear_rows(self):
        for r in self.rows[:]:
            self.rows.remove(r)
            self.scroll_layout.removeWidget(r)
            r.deleteLater()

    def get_all_params(self):
        return [r.get_params() for r in self.rows]


class SignalGeneratorApp(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('水声通信信号生成器')
        self.resize(1400, 950)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QVBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        # ── Global parameters ──
        global_layout = QtWidgets.QHBoxLayout()

        global_layout.addWidget(QtWidgets.QLabel('采样率(Hz)'))
        self.fs_edit = NumberEdit('96000', '采样率 Hz')
        global_layout.addWidget(self.fs_edit)

        global_layout.addWidget(QtWidgets.QLabel('STFT窗长'))
        self.nfft_edit = NumberEdit('1024', 'STFT FFT点数')
        global_layout.addWidget(self.nfft_edit)

        global_layout.addWidget(QtWidgets.QLabel('信噪比 SNR(dB)'))
        self.snr_edit = QtWidgets.QLineEdit('')
        self.snr_edit.setFixedWidth(60)
        self.snr_edit.setPlaceholderText('不加噪')
        self.snr_edit.setToolTip('留空表示不添加噪声')
        global_layout.addWidget(self.snr_edit)

        global_layout.addWidget(QtWidgets.QLabel('输出文件'))
        self.outfile_edit = QtWidgets.QLineEdit('output.wav')
        self.outfile_edit.setFixedWidth(150)
        global_layout.addWidget(self.outfile_edit)

        self.gen_btn = QtWidgets.QPushButton('生成信号')
        self.gen_btn.setStyleSheet(
            'QPushButton { font-size: 13px; padding: 5px 18px; '
            'background-color: #1565C0; color: white; border-radius: 4px; font-weight: bold; }'
            'QPushButton:hover { background-color: #0D47A1; }'
        )
        self.gen_btn.clicked.connect(self.generate)
        global_layout.addWidget(self.gen_btn)
        global_layout.addStretch()
        main_layout.addLayout(global_layout)

        # ── Segment table ──
        seg_label = QtWidgets.QLabel('信号段列表（每行一个信号段，可独立配置类型/参数/间隔）')
        seg_label.setStyleSheet('font-weight: bold; font-size: 11px; color: #555;')
        main_layout.addWidget(seg_label)

        self.seg_table = SegmentTable()
        main_layout.addWidget(self.seg_table)

        # ── Plots + Info panel (horizontal layout) ──
        plot_panel = QtWidgets.QWidget()
        plot_layout = QtWidgets.QHBoxLayout(plot_panel)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.setSpacing(6)
        main_layout.addWidget(plot_panel, stretch=1)

        self.graphics = pg.GraphicsLayoutWidget()
        plot_layout.addWidget(self.graphics, stretch=1)

        # STFT plot (top)
        self.stft_plot = self.graphics.addPlot(row=0, col=0, title='STFT 时频谱图 (滚轮缩放 | 右键拖拽平移 | 左键框选放大)')
        self.stft_plot.setLabel('left', '频率', units='Hz')
        self.stft_plot.setLabel('bottom', '时间', units='s')
        self.img_item = pg.ImageItem()
        self.stft_plot.addItem(self.img_item)
        self.colorbar = pg.ColorBarItem(values=(0, 1), colorMap='viridis', width=15,
                                         interactive=False)
        self.colorbar.setImageItem(self.img_item)

        # Cursor crosshair for STFT
        self.v_line = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen('w', width=0.5, style=QtCore.Qt.DashLine))
        self.h_line = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen('w', width=0.5, style=QtCore.Qt.DashLine))
        self.stft_plot.addItem(self.v_line, ignoreBounds=True)
        self.stft_plot.addItem(self.h_line, ignoreBounds=True)
        self.cursor_label = pg.TextItem('', anchor=(0, 1), color='w', fill=(0, 0, 0, 150))
        self.stft_plot.addItem(self.cursor_label)

        self.stft_plot.scene().sigMouseMoved.connect(self._stft_mouse_move)

        # Time domain plot (bottom)
        self.time_plot = self.graphics.addPlot(row=1, col=0, title='时域波形')
        self.time_plot.setLabel('left', '幅度')
        self.time_plot.setLabel('bottom', '时间', units='s')
        self.time_curve = self.time_plot.plot(pen='c')
        self.downsample_info = pg.TextItem('', anchor=(0, 0), color=(200, 200, 200))
        self.time_plot.addItem(self.downsample_info)
        self.downsample_info.hide()

        self.graphics.ci.layout.setRowStretchFactor(0, 3)
        self.graphics.ci.layout.setRowStretchFactor(1, 1)

        self.time_plot.setXLink(self.stft_plot)

        # ── Info panel (right side) ──
        self.info_text = QtWidgets.QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setFixedWidth(260)
        self.info_text.setStyleSheet(
            'QTextEdit { background: #1a1a2e; color: #e0e0e0; font-family: Consolas; font-size: 11px; '
            'border: 1px solid #333; border-radius: 4px; padding: 4px; }'
        )
        plot_layout.addWidget(self.info_text)

        # ── Status bar ──
        self.status = self.statusBar()
        self.status.showMessage('就绪 — 配置参数后点击"生成信号"')

        self.current_signal = None
        self.current_fs = None

    def _stft_mouse_move(self, pos):
        if self.current_signal is None:
            return
        vb = self.stft_plot.vb
        if vb.sceneBoundingRect().contains(pos):
            mouse_point = vb.mapSceneToView(pos)
            t_val = mouse_point.x()
            f_val = mouse_point.y()
            self.v_line.setPos(t_val)
            self.h_line.setPos(f_val)
            self.cursor_label.setText(f'  t={t_val:.4f}s\n  f={f_val:.0f}Hz  ')
            self.cursor_label.setPos(t_val, f_val)
            self.v_line.show()
            self.h_line.show()
            self.cursor_label.show()
        else:
            self.v_line.hide()
            self.h_line.hide()
            self.cursor_label.hide()

    def add_noise(self, signal, snr_db):
        signal_power = np.mean(signal ** 2)
        if signal_power < 1e-16:
            return signal
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = np.sqrt(noise_power) * np.random.randn(len(signal))
        return signal + noise

    def generate(self):
        try:
            fs = int(self.fs_edit.value())
            if fs < 1000:
                fs = 96000
            seg_params = self.seg_table.get_all_params()
            if not seg_params:
                self.status.showMessage('请先配置信号段参数')
                return

            all_segments = []
            seg_info_lines = []
            cumulative_t = 0.0

            for idx, params in enumerate(seg_params):
                if idx > 0:
                    gap_samples = int(params['gap_before'] * fs) if params['gap_before'] > 0 else 0
                    gap_dur = gap_samples / fs
                    if gap_samples > 0:
                        all_segments.append(np.zeros(gap_samples))
                        cumulative_t += gap_dur
                        seg_info_lines.append(f'  [{idx+1}] 间隔 {gap_dur:.3f}s')

                seg_signal = generate_signal(
                    params['type'], fs, params['fc'], params['bw'],
                    params['duration'], params['order'],
                    params['num_signals'], params['rep_period']
                )
                all_segments.append(seg_signal)
                seg_dur = len(seg_signal) / fs
                cumulative_t += seg_dur
                order_str = f'({params["order"]}阶)' if params['type'] in NEEDS_ORDER else ''
                seg_info_lines.append(
                    f'  [{idx+1}] {params["type"]}{order_str} '
                    f'fc={params["fc"]:.0f}Hz bw={params["bw"]:.0f}Hz '
                    f'时长={seg_dur:.3f}s 个数={params["num_signals"]}'
                )

            combined = np.concatenate(all_segments) if all_segments else np.zeros(0)
            total_dur = len(combined) / fs

            snr_text = self.snr_edit.text().strip()
            snr_applied = None
            if snr_text and snr_text.lower() != 'none':
                try:
                    snr_db = float(snr_text)
                    combined = self.add_noise(combined, snr_db)
                    snr_applied = snr_db
                except ValueError:
                    pass

            peak = np.max(np.abs(combined))
            if peak > 1e-10:
                combined = combined / peak * 0.95

            self.current_signal = combined
            self.current_fs = fs

            outfile = self.outfile_edit.text().strip() or 'output.wav'
            wav_data = (combined * 32767).astype(np.int16)
            wavfile.write(outfile, fs, wav_data)

            # Update info panel
            info = (
                f'=== 信号概要 ===\n'
                f'采样率: {fs} Hz\n'
                f'总时长: {total_dur:.4f}s\n'
                f'采样点数: {len(combined)}\n'
                f'峰值幅度: {peak:.4f}\n'
                f'输出文件: {outfile}\n'
            )
            if snr_applied is not None:
                info += f'SNR: {snr_applied:.1f} dB\n'
            info += f'\n=== 信号段详情 ===\n'
            info += '\n'.join(seg_info_lines)
            self.info_text.setPlainText(info)

            self.status.showMessage(
                f'已生成 → {outfile}  |  总时长: {total_dur:.3f}s  |  采样点: {len(combined):,}'
            )
            self.update_plots(combined, fs)

        except Exception as e:
            self.status.showMessage(f'错误: {str(e)}')
            import traceback
            traceback.print_exc()

    def update_plots(self, signal, fs):
        nfft = int(self.nfft_edit.value())
        if nfft < 64:
            nfft = 64
        nperseg = min(nfft, len(signal) // 4)
        if nperseg < 16:
            nperseg = 16
        noverlap = int(nperseg * 0.75)

        f, t, Sxx = sig.spectrogram(signal, fs=fs, nperseg=nperseg, noverlap=noverlap,
                                     window='hann', scaling='density')
        Sxx_db = 10 * np.log10(np.maximum(Sxx, 1e-16))

        # Use robust percentile range for color scaling
        flat = Sxx_db.flatten()
        vmin = np.percentile(flat, 3)
        vmax = np.percentile(flat, 97)
        if vmax - vmin < 1:
            vmax = vmin + 10

        tr = QtCore.QRectF(t[0] if len(t) > 0 else 0, f[0],
                           (t[-1] - t[0]) if len(t) > 0 else 1, f[-1] - f[0])
        self.img_item.setImage(Sxx_db, rect=tr, autoLevels=False)
        self.img_item.setLevels([vmin, vmax])
        self.colorbar.setLevels(low=vmin, high=vmax)

        # Time domain: downsample if too many points for display speed
        MAX_DISP_POINTS = 50000
        npts = len(signal)
        if npts > MAX_DISP_POINTS:
            stride = npts // MAX_DISP_POINTS
            ds_signal = signal[::stride]
            t_wave = np.arange(0, npts, stride) / fs
            self.downsample_info.setText(f' 显示降采样 {stride}:1')
            self.downsample_info.setPos(t_wave[-1] * 0.95, np.max(signal) * 0.9)
            self.downsample_info.show()
        else:
            ds_signal = signal
            t_wave = np.arange(npts) / fs
            self.downsample_info.hide()

        self.time_curve.setData(t_wave, ds_signal)
        self.stft_plot.autoRange()
        self.time_plot.autoRange()


def main():
    pg.setConfigOptions(imageAxisOrder='row-major')
    pg.setConfigOption('background', 'k')
    pg.setConfigOption('foreground', 'w')

    app = QtWidgets.QApplication(sys.argv)
    app.setStyle('Fusion')

    font = app.font()
    font.setPointSize(9)
    app.setFont(font)

    window = SignalGeneratorApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
