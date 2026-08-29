#!/usr/bin/env python3
"""
FindPhone Pro
=============
Restored 360-degree direction sweep.
Added Auto-Detect for local WiFi (ARP table) + Bluetooth.
"""

import sys
import asyncio
import time
import math
import subprocess
import re
import platform
import threading
import socket
import numpy as np
import sounddevice as sd
from collections import deque
from typing import Optional

try:
    from bleak import BleakScanner
    from bleak.exc import BleakError
except ImportError:
    print("Please install bleak: pip install bleak")
    sys.exit(1)

from PySide6.QtCore import (Qt, QObject, QThread, Signal, QTimer, QRectF, 
                            QPoint, QEvent, QPointF)
from PySide6.QtGui import (QPainter, QColor, QPen, QBrush, QFont, QPainterPath, 
                           QRadialGradient, QLinearGradient, QPolygon)
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                               QHBoxLayout, QPushButton, QLabel, QLineEdit, 
                               QTableWidget, QTableWidgetItem, QHeaderView, 
                               QDialog, QCheckBox, QProgressBar, QTabWidget)

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
QSS = """
QMainWindow, QWidget {
    background-color: #05080f;
    color: #ffffff;
    font-family: 'SF Pro Display', 'Segoe UI', 'Helvetica Neue', Arial;
}
QLabel {
    color: #ffffff;
    font-size: 14px;
}
QLabel#Title {
    font-size: 32px;
    font-weight: bold;
    color: #ffffff;
}
QLabel#Subtitle {
    font-size: 14px;
    color: #6b7280;
}
QLabel#BigValue {
    font-size: 42px;
    font-weight: bold;
    color: #00e0ff;
}
QLabel#SmallLabel {
    font-size: 11px;
    color: #6b7280;
    text-transform: uppercase;
}
QLabel#HintLabel {
    font-size: 14px;
    color: #00e0ff;
    font-weight: bold;
}
QPushButton {
    background-color: #1a2536;
    border: 1px solid #2a3a4e;
    border-radius: 12px;
    padding: 12px 20px;
    font-size: 14px;
    color: #ffffff;
}
QPushButton:hover {
    background-color: #243349;
    border: 1px solid #00e0ff;
}
QPushButton:disabled {
    color: #4a5a6a;
    background-color: #111722;
    border: 1px solid #111722;
}
QPushButton#Primary {
    background-color: #00e0ff;
    border: none;
    color: #000000;
    font-weight: bold;
}
QPushButton#Primary:hover {
    background-color: #00b8d4;
}
QLineEdit {
    background-color: #0f1623;
    border: 1px solid #1a2536;
    border-radius: 12px;
    padding: 12px 16px;
    color: #ffffff;
    font-family: 'SF Mono', 'Consolas', monospace;
    font-size: 14px;
}
QLineEdit:focus {
    border: 1px solid #00e0ff;
}
QTableWidget {
    background-color: #0f1623;
    border: 1px solid #1a2536;
    border-radius: 12px;
    gridline-color: #1a2536;
    outline: none;
}
QHeaderView::section {
    background-color: #0f1623;
    color: #6b7280;
    padding: 8px;
    border: none;
    border-bottom: 1px solid #1a2536;
    font-weight: bold;
}
QTableWidget::item {
    padding: 8px;
    border-bottom: 1px solid #1a2536;
}
QTableWidget::item:selected {
    background-color: #002838;
    color: #00e0ff;
}
QProgressBar {
    background-color: #0f1623;
    border: 1px solid #1a2536;
    border-radius: 4px;
    text-align: center;
    color: #ffffff;
}
QProgressBar::chunk {
    background-color: #00e0ff;
    border-radius: 3px;
}
QCheckBox {
    color: #6b7280;
    spacing: 8px;
}
QCheckBox::indicator {
    width: 18px;
    height: 18px;
    border-radius: 4px;
    border: 1px solid #2a3a4e;
    background: #0f1623;
}
QCheckBox::indicator:checked {
    background: #00e0ff;
    border: 1px solid #00e0ff;
}
QTabWidget::pane {
    border: 1px solid #1a2536;
    border-radius: 12px;
    background: #0f1623;
}
QTabBar::tab {
    background: #0f1623;
    color: #6b7280;
    padding: 8px 16px;
    border: 1px solid #1a2536;
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
}
QTabBar::tab:selected {
    background: #1a2536;
    color: #00e0ff;
}
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def rssi_to_distance(rssi: int) -> float:
    if rssi == 0: return -1.0
    return 10 ** ((-59 - rssi) / 27.0)

# ---------------------------------------------------------------------------
# Audio Engine (Geiger Counter Style)
# ---------------------------------------------------------------------------
class GeigerAudioEngine:
    def __init__(self):
        self.stream = None
        self.target_rssi = -100.0
        self.current_rssi = -100.0
        self.sample_rate = 44100
        self.sample_idx = 0
        self.next_tick_sample = 0
        self.click_env = 0.0
        self.is_playing = False

    def start(self):
        if self.is_playing: return
        try:
            self.stream = sd.OutputStream(callback=self._callback, samplerate=self.sample_rate, 
                                           blocksize=1024, channels=1, dtype='float32')
            self.stream.start()
            self.is_playing = True
        except Exception as e:
            print(f"Audio init failed: {e}")

    def stop(self):
        if self.stream and self.is_playing:
            self.stream.stop()
            self.stream.close()
            self.stream = None
            self.is_playing = False

    def update_rssi(self, rssi: float):
        self.target_rssi = float(rssi if rssi else -100.0)

    def _callback(self, outdata, frames, time, status):
        self.current_rssi += (self.target_rssi - self.current_rssi) * 0.05
        
        norm = max(0.0, min(1.0, (self.current_rssi + 100) / 70.0))
        interval_sec = max(0.05, 3.0 - (norm * 2.95))
        interval_samples = int(self.sample_rate * interval_sec)
        
        buffer = np.zeros(frames, dtype=np.float32)
        
        for i in range(frames):
            if self.sample_idx >= self.next_tick_sample:
                self.click_env = 1.0
                self.next_tick_sample = self.sample_idx + interval_samples
                
            if self.click_env > 0.001:
                val = np.sign(np.sin(2 * np.pi * 1200 * (self.sample_idx / self.sample_rate)))
                val += (np.random.rand() - 0.5) * 0.5
                buffer[i] = self.click_env * val * 0.3
                self.click_env *= 0.88
            else:
                buffer[i] = 0.0
                
            self.sample_idx += 1
            
        outdata[:] = buffer.reshape(-1, 1)

# ---------------------------------------------------------------------------
# Custom Widgets
# ---------------------------------------------------------------------------
class SignalMeter(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(300, 300)
        self.value = 0.0
        self.smooth_rssi = -100
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update)
        self.timer.start(33)

    def set_rssi(self, rssi):
        self.smooth_rssi = rssi if rssi else -100
        self.value = max(0.0, min(1.0, (self.smooth_rssi + 100) / 70.0))

    def paintEvent(self, event: QEvent):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        
        w = self.width()
        h = self.height()
        cx = w // 2
        cy = h // 2 + 20
        max_r = min(w, h) // 2 - 40
        
        p.setPen(QPen(QColor("#1a2536"), 16, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(QRectF(cx - max_r, cy - max_r, max_r*2, max_r*2), 225 * 16, 270 * 16)
        
        if self.value < 0.5:
            k = self.value * 2
            r = int(0 + (239 - 0) * k)
            g = int(224 + (68 - 224) * k)
            b = int(255 + (68 - 255) * k)
        else:
            k = (self.value - 0.5) * 2
            r = int(239)
            g = int(68 + (0 - 68) * k)
            b = int(68 + (0 - 68) * k)
            
        color = QColor(r, g, b)
        
        if self.value > 0.01:
            p.setPen(QPen(color, 16, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(QRectF(cx - max_r, cy - max_r, max_r*2, max_r*2), 225 * 16, int(-270 * 16 * self.value))
        
        glow = QRadialGradient(cx, cy, max_r)
        glow.setColorAt(0, QColor(color.red(), color.green(), color.blue(), int(80 * self.value)))
        glow.setColorAt(1, QColor(0, 0, 0, 0))
        p.setBrush(QBrush(glow))
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPoint(cx, cy), max_r-10, max_r-10)
        
        p.setPen(QColor("#ffffff"))
        p.setFont(QFont("SF Pro Display", 42, QFont.Bold))
        p.drawText(QRectF(cx - max_r, cy - max_r, max_r*2, max_r*2), Qt.AlignCenter, f"{self.smooth_rssi}")
        
        p.setFont(QFont("SF Pro Display", 12))
        p.setPen(QColor("#6b7280"))
        p.drawText(QRectF(cx - max_r, cy + 20, max_r*2, max_r*2), Qt.AlignHCenter | Qt.AlignTop, "dBm (Smoothed)")

class CompassWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(200, 200)
        self.angle = 0
        self.sweep_angle = 0
        self.is_sweeping = False
        self.locked = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)

    def tick(self):
        if self.is_sweeping:
            self.sweep_angle = (self.sweep_angle + 6) % 360
        self.update()

    def start_sweep(self):
        self.is_sweeping = True
        self.locked = False
        self.sweep_angle = 0

    def lock_direction(self, angle):
        self.is_sweeping = False
        self.angle = angle
        self.locked = True
        self.update()

    def reset(self):
        self.is_sweeping = False
        self.locked = False
        self.sweep_angle = 0
        self.update()

    def paintEvent(self, event: QEvent):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        
        w = self.width()
        h = self.height()
        cx = w // 2
        cy = h // 2
        max_r = min(w, h) // 2 - 20
        
        p.setBrush(QColor("#0f1623"))
        p.setPen(QPen(QColor("#1a2536"), 2))
        p.drawEllipse(QPoint(cx, cy), max_r, max_r)
        
        p.setPen(QPen(QColor("#2a3a4e"), 1))
        p.drawLine(cx, cy - max_r, cx, cy + max_r)
        p.drawLine(cx - max_r, cy, cx + max_r, cy)
        
        p.setPen(QColor("#6b7280"))
        p.setFont(QFont("SF Pro Display", 10, QFont.Bold))
        p.drawText(QRectF(cx - 15, cy - max_r, 30, 20), Qt.AlignCenter, "N")
        p.drawText(QRectF(cx - 15, cy + max_r - 20, 30, 20), Qt.AlignCenter, "S")
        p.drawText(QRectF(cx + max_r - 15, cy - 10, 30, 20), Qt.AlignCenter, "E")
        p.drawText(QRectF(cx - max_r - 15, cy - 10, 30, 20), Qt.AlignCenter, "W")

        if self.is_sweeping:
            rad = math.radians(self.sweep_angle - 90)
            x2 = cx + (max_r - 10) * math.cos(rad)
            y2 = cy + (max_r - 10) * math.sin(rad)
            p.setPen(QPen(QColor("#00e0ff"), 3))
            p.drawLine(cx, cy, int(x2), int(y2))
        elif self.locked:
            rad = math.radians(self.angle - 90)
            x2 = cx + (max_r - 10) * math.cos(rad)
            y2 = cy + (max_r - 10) * math.sin(rad)
            p.setPen(QPen(QColor("#ff007a"), 3))
            p.drawLine(cx, cy, int(x2), int(y2))
            
            arrow_size = 12
            angle1 = math.radians(self.angle - 90 - 145)
            angle2 = math.radians(self.angle - 90 + 145)
            x3 = x2 + arrow_size * math.cos(angle1)
            y3 = y2 + arrow_size * math.sin(angle1)
            x4 = x2 + arrow_size * math.cos(angle2)
            y4 = y2 + arrow_size * math.sin(angle2)
            
            path = QPainterPath()
            path.moveTo(x2, y2)
            path.lineTo(x3, y3)
            path.lineTo(x4, y4)
            path.closeSubpath()
            p.fillPath(path, QBrush(QColor("#ff007a")))
            
            p.setBrush(QColor("#ff007a"))
            p.setPen(Qt.NoPen)
            p.drawEllipse(QPoint(cx, cy), 6, 6)
            
            p.setPen(QColor("#ff007a"))
            p.setFont(QFont("SF Pro Display", 11, QFont.Bold))
            p.drawText(QRectF(cx - max_r, cy + max_r + 10, max_r*2, 20), Qt.AlignCenter, f"Target: {int(self.angle)}°")
        else:
            p.setPen(QColor("#4a5a6a"))
            p.setFont(QFont("SF Pro Display", 11))
            p.drawText(QRectF(cx - max_r, cy + max_r + 10, max_r*2, 20), Qt.AlignCenter, "Direction: Idle")

class GraphWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(100)
        self.history = deque([-100]*100, maxlen=100)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update)
        self.timer.start(100)

    def add_point(self, rssi):
        if rssi is None: rssi = -100
        self.history.append(rssi)

    def reset(self):
        self.history.clear()
        self.history.extend([-100]*100)

    def paintEvent(self, event: QEvent):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#0f1623"))
        
        w = self.width()
        h = self.height()
        padding = 10
        
        p.setPen(QPen(QColor("#1a2536"), 1, Qt.DotLine))
        for i in range(1, 4):
            y = int(h * (i/4))
            p.drawLine(0, y, w, y)

        if not any(self.history): return

        def map_y(rssi):
            r = max(-100, min(-30, rssi))
            norm = (r + 100) / 70.0
            return h - padding - (norm * (h - padding*2))

        path = QPainterPath()
        path.moveTo(0, h)
        points = []
        step = w / (len(self.history)-1)
        for i, rssi in enumerate(self.history):
            x = int(i * step)
            y = map_y(rssi)
            points.append((x, y))
            path.lineTo(x, y)
        path.lineTo(w, h)
        path.closeSubpath()

        grad = QLinearGradient(0, 0, 0, h)
        grad.setColorAt(0, QColor(0, 224, 255, 150))
        grad.setColorAt(1, QColor(0, 224, 255, 0))
        p.fillPath(path, QBrush(grad))

        line_path = QPainterPath()
        if points:
            line_path.moveTo(points[0][0], points[0][1])
            for x, y in points[1:]:
                line_path.lineTo(x, y)
            p.setPen(QPen(QColor("#00e0ff"), 2))
            p.setBrush(Qt.NoBrush)
            p.drawPath(line_path)

# ---------------------------------------------------------------------------
# Network & Bluetooth Background Worker
# ---------------------------------------------------------------------------
class BluetoothWorker(QObject):
    device_found = Signal(dict)
    scan_finished = Signal()
    scan_error = Signal(str)
    rssi_update = Signal(int)
    wifi_scan_finished = Signal(list)

    def __init__(self):
        super().__init__()
        self.scanning = False
        self.tracking = False
        self.tracked_mac = ""
        self._loop = None
        self._thread = QThread()
        self.moveToThread(self._thread)
        self._thread.started.connect(self._run_loop)
        self._thread.start()

    def _run_loop(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def submit(self, coro):
        if self._loop:
            asyncio.run_coroutine_threadsafe(coro, self._loop)

    def cleanup(self):
        self.scanning = False
        self.tracking = False
        if self._loop:
            try:
                self._loop.call_soon_threadsafe(self._loop.stop)
            except:
                pass
        if self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(1000)

    def start_scan(self):
        if self.scanning: return
        self.scanning = True
        self.submit(self._scan_async())

    def stop_scan(self):
        self.scanning = False

    async def _scan_async(self):
        def cb(device, adv):
            info = {
                "name": device.name or "(unknown)",
                "mac": device.address,
                "rssi": adv.rssi,
                "dist": rssi_to_distance(adv.rssi)
            }
            self.device_found.emit(info)

        try:
            async with BleakScanner(detection_callback=cb):
                while self.scanning:
                    await asyncio.sleep(0.5)
        except Exception as e:
            self.scan_error.emit(str(e))
        finally:
            self.scanning = False
            self.scan_finished.emit()

    def start_track(self, mac):
        self.tracking = True
        self.tracked_mac = mac
        self.submit(self._track_async())

    def stop_track(self):
        self.tracking = False

    async def _track_async(self):
        target = self.tracked_mac
        latest = {"rssi": -100}
        
        def cb(device, adv):
            if device.address == target:
                latest["rssi"] = adv.rssi
                self.rssi_update.emit(adv.rssi)

        try:
            async with BleakScanner(detection_callback=cb):
                while self.tracking:
                    await asyncio.sleep(0.2)
                    self.rssi_update.emit(latest["rssi"])
        except Exception as e:
            self.scan_error.emit(str(e))
            self.tracking = False

    def get_local_ip(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(('10.255.255.255', 1))
            IP = s.getsockname()[0]
        except Exception:
            IP = '127.0.0.1'
        finally:
            s.close()
        return IP

    def scan_wifi(self):
        devices = []
        try:
            local_ip = self.get_local_ip()
            parts = local_ip.split('.')
            broadcast_ip = f"{parts[0]}.{parts[1]}.{parts[2]}.255"
            
            # Ping the specific subnet broadcast to wake up devices and populate ARP table
            if platform.system().lower() == "windows":
                subprocess.call(["ping", "-n", "2", "-w", "500", broadcast_ip], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                subprocess.call(["ping", "-c", "2", "-b", broadcast_ip], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
            # Read the ARP table
            output = subprocess.check_output(["arp", "-a"]).decode(errors='replace')
            lines = output.split('\n')
            
            # Regex to match IP and MAC addresses across different OS formats
            pattern = re.compile(r'(\d+\.\d+\.\d+\.\d+).*?([0-9a-fA-F]{2}[:-][0-9a-fA-F]{2}[:-][0-9a-fA-F]{2}[:-][0-9a-fA-F]{2}[:-][0-9a-fA-F]{2}[:-][0-9a-fA-F]{2}[:-][0-9a-fA-F]{2})')
            
            for line in lines:
                match = pattern.search(line)
                if match:
                    ip = match.group(1)
                    mac = match.group(2).lower()
                    # Filter out broadcast and empty macs
                    if mac != "ff:ff:ff:ff:ff:ff" and not mac.startswith("00:00:00:00:00:00"):
                        devices.append({"name": f"IP: {ip}", "mac": mac, "rssi": "N/A", "dist": -1})
        except Exception as e:
            print(f"WiFi Scan Error: {e}")
            
        self.wifi_scan_finished.emit(devices)

# ---------------------------------------------------------------------------
# Scan Dialog
# ---------------------------------------------------------------------------
class ScanDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Scan Nearby Devices")
        self.setStyleSheet(QSS)
        self.resize(500, 500)
        self.selected_mac = ""
        
        layout = QVBoxLayout(self)
        
        btn_box = QHBoxLayout()
        self.scan_bt_btn = QPushButton("🔍 Scan Bluetooth")
        self.scan_bt_btn.setObjectName("Primary")
        btn_box.addWidget(self.scan_bt_btn)
        self.scan_wifi_btn = QPushButton("📶 Scan WiFi Network")
        btn_box.addWidget(self.scan_wifi_btn)
        layout.addLayout(btn_box)

        self.tabs = QTabWidget()
        self.bt_table = QTableWidget(0, 4)
        self.bt_table.setHorizontalHeaderLabels(["Name", "MAC Address", "RSSI", "Distance"])
        self.bt_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.bt_table.verticalHeader().setVisible(False)
        self.bt_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.bt_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tabs.addTab(self.bt_table, "Bluetooth")
        
        self.wifi_table = QTableWidget(0, 2)
        self.wifi_table.setHorizontalHeaderLabels(["IP / Name", "MAC Address"])
        self.wifi_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.wifi_table.verticalHeader().setVisible(False)
        self.wifi_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.wifi_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tabs.addTab(self.wifi_table, "Local WiFi")
        
        layout.addWidget(self.tabs)

        self.select_btn = QPushButton("Select Selected Device")
        self.select_btn.setObjectName("Primary")
        layout.addWidget(self.select_btn)

        self.scan_bt_btn.clicked.connect(self.on_scan_bt)
        self.scan_wifi_btn.clicked.connect(self.on_scan_wifi)
        self.select_btn.clicked.connect(self.on_select)

    def on_scan_bt(self):
        self.bt_table.setRowCount(0)
        self.scan_bt_btn.setEnabled(False)
        self.parent().start_bg_scan()

    def on_scan_wifi(self):
        self.wifi_table.setRowCount(0)
        self.scan_wifi_btn.setEnabled(False)
        self.parent().start_bg_wifi_scan()

    def on_select(self):
        table = self.tabs.currentWidget()
        rows = table.selectionModel().selectedRows()
        if rows:
            self.selected_mac = table.item(rows[0].row(), 1).text()
            self.accept()

    def add_bt_device(self, info: dict):
        for i in range(self.bt_table.rowCount()):
            if self.bt_table.item(i, 1).text() == info["mac"]:
                self.bt_table.item(i, 2).setText(f"{info['rssi']} dBm")
                self.bt_table.item(i, 3).setText(f"{info['dist']:.1f} m")
                return
        row = self.bt_table.rowCount()
        self.bt_table.insertRow(row)
        self.bt_table.setItem(row, 0, QTableWidgetItem(info["name"]))
        self.bt_table.setItem(row, 1, QTableWidgetItem(info["mac"]))
        self.bt_table.setItem(row, 2, QTableWidgetItem(f"{info['rssi']} dBm"))
        self.bt_table.setItem(row, 3, QTableWidgetItem(f"{info['dist']:.1f} m"))

    def add_wifi_devices(self, devices: list):
        self.scan_wifi_btn.setEnabled(True)
        self.wifi_table.setRowCount(0)
        for dev in devices:
            row = self.wifi_table.rowCount()
            self.wifi_table.insertRow(row)
            self.wifi_table.setItem(row, 0, QTableWidgetItem(dev["name"]))
            self.wifi_table.setItem(row, 1, QTableWidgetItem(dev["mac"]))

# ---------------------------------------------------------------------------
# Main Application Window
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FindPhone Pro")
        self.resize(900, 750)
        self.setStyleSheet(QSS)
        
        self.worker = BluetoothWorker()
        self.audio = GeigerAudioEngine()
        self.tracking_active = False
        
        self.ema_alpha = 0.08
        self.smoothed_rssi = -100.0
        self.total_rssi = 0.0
        self.readings_count = 0
        
        self.is_sweeping = False
        self.sweep_start_time = 0
        self.sweep_readings = []
        
        self._build_ui()
        self._connect_signals()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        
        root = QHBoxLayout(central)
        root.setContentsMargins(15, 15, 15, 15)
        root.setSpacing(15)

        # ==== LEFT PANEL ====
        left_frame = QWidget()
        left_layout = QVBoxLayout(left_frame)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(15)
        
        title = QLabel("FindPhone Pro")
        title.setObjectName("Title")
        left_layout.addWidget(title)
        
        sub = QLabel("Enter MAC address or scan nearby to begin tracking.")
        sub.setObjectName("Subtitle")
        left_layout.addWidget(sub)
        
        input_row = QHBoxLayout()
        self.mac_input = QLineEdit()
        self.mac_input.setPlaceholderText("AA:BB:CC:DD:EE:FF")
        self.scan_dialog_btn = QPushButton("Scan")
        input_row.addWidget(self.mac_input)
        input_row.addWidget(self.scan_dialog_btn)
        left_layout.addLayout(input_row)

        self.track_btn = QPushButton("Start Tracking")
        self.track_btn.setObjectName("Primary")
        self.track_btn.setMinimumHeight(45)
        left_layout.addWidget(self.track_btn)

        self.meter = SignalMeter()
        left_layout.addWidget(self.meter, 1)

        stats = QHBoxLayout()
        stats.setSpacing(10)
        
        self.dist_val = QLabel("~ -- m")
        self.dist_val.setObjectName("BigValue")
        self.dist_val.setAlignment(Qt.AlignCenter)
        stats.addWidget(self.dist_val)
        
        self.avg_val = QLabel("-- dBm")
        self.avg_val.setObjectName("BigValue")
        self.avg_val.setAlignment(Qt.AlignCenter)
        stats.addWidget(self.avg_val)
        left_layout.addLayout(stats)

        self.dist_lbl = QLabel("Est. Distance")
        self.dist_lbl.setObjectName("SmallLabel")
        self.dist_lbl.setAlignment(Qt.AlignCenter)
        
        self.avg_lbl = QLabel("Avg RSSI (Session)")
        self.avg_lbl.setObjectName("SmallLabel")
        self.avg_lbl.setAlignment(Qt.AlignCenter)
        
        stats_lbls = QHBoxLayout()
        stats_lbls.addWidget(self.dist_lbl)
        stats_lbls.addWidget(self.avg_lbl)
        left_layout.addLayout(stats_lbls)

        root.addWidget(left_frame, 2)

        # ==== RIGHT PANEL ====
        right_frame = QWidget()
        right_layout = QVBoxLayout(right_frame)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(15)
        
        dir_title = QLabel("Directional Finder")
        dir_title.setObjectName("Subtitle")
        right_layout.addWidget(dir_title)
        
        self.compass = CompassWidget()
        right_layout.addWidget(self.compass, 1)
        
        self.dir_btn = QPushButton("🧭 Locate Direction")
        self.dir_btn.setObjectName("Primary")
        right_layout.addWidget(self.dir_btn)
        
        self.dir_hint = QLabel("Click 'Locate', hold laptop to chest, and spin 360° right over 10s.")
        self.dir_hint.setObjectName("HintLabel")
        self.dir_hint.setAlignment(Qt.AlignCenter)
        self.dir_hint.setWordWrap(True)
        right_layout.addWidget(self.dir_hint)

        self.sweep_progress = QProgressBar()
        self.sweep_progress.setVisible(False)
        right_layout.addWidget(self.sweep_progress)

        graph_title = QLabel("Signal History")
        graph_title.setObjectName("Subtitle")
        right_layout.addWidget(graph_title)
        self.graph = GraphWidget()
        right_layout.addWidget(self.graph)

        audio_layout = QHBoxLayout()
        audio_layout.addStretch()
        self.audio_chk = QCheckBox("Enable Geiger Audio")
        self.audio_chk.setChecked(True)
        audio_layout.addWidget(self.audio_chk)
        audio_layout.addStretch()
        right_layout.addLayout(audio_layout)

        root.addWidget(right_frame, 1)

    def _connect_signals(self):
        self.track_btn.clicked.connect(self.on_track)
        self.dir_btn.clicked.connect(self.on_locate_direction)
        self.scan_dialog_btn.clicked.connect(self.open_scan_dialog)
        self.audio_chk.stateChanged.connect(self.on_audio_toggle)
        
        self.worker.device_found.connect(self.on_device_found)
        self.worker.scan_finished.connect(self.on_scan_done)
        self.worker.scan_error.connect(self.on_error)
        self.worker.rssi_update.connect(self.on_rssi_update)
        self.worker.wifi_scan_finished.connect(self.on_wifi_scan_done)

    # --- Handlers ---
    def on_track(self):
        if self.tracking_active:
            self.stop_tracking()
        else:
            mac = self.mac_input.text().strip()
            if not mac: return
            self.start_tracking(mac)

    def start_tracking(self, mac: str):
        self.tracking_active = True
        self.track_btn.setText("Stop Tracking")
        self.track_btn.setStyleSheet("background-color: #ff3366; color: #ffffff; font-weight: bold; border: none; border-radius: 12px; padding: 12px 20px;")
        
        self.graph.reset()
        self.smoothed_rssi = -100.0
        self.total_rssi = 0.0
        self.readings_count = 0
        self.mac_input.setEnabled(False)
        self.scan_dialog_btn.setEnabled(False)
        
        if self.audio_chk.isChecked():
            self.audio.start()
            
        self.worker.start_track(mac)

    def stop_tracking(self):
        self.tracking_active = False
        self.track_btn.setText("Start Tracking")
        self.track_btn.setStyleSheet("")
        
        self.mac_input.setEnabled(True)
        self.scan_dialog_btn.setEnabled(True)
        self.audio.stop()
        self.worker.stop_track()
        self.meter.set_rssi(-100)
        self.compass.reset()
        self.is_sweeping = False
        self.sweep_progress.setVisible(False)
        self.dir_btn.setEnabled(True)

    def on_locate_direction(self):
        if not self.tracking_active: return
        
        self.is_sweeping = True
        self.sweep_start_time = time.time()
        self.sweep_readings.clear()
        self.sweep_progress.setVisible(True)
        self.sweep_progress.setRange(0, 100)
        self.dir_btn.setEnabled(False)
        self.compass.start_sweep()
        self.dir_hint.setText("🔴 SPIN NOW! Hold laptop flat and slowly turn 360° to your right...")

        QTimer.singleShot(10000, self.finish_sweep)

    def finish_sweep(self):
        if not self.is_sweeping: return
        self.is_sweeping = False
        self.dir_btn.setEnabled(True)
        self.sweep_progress.setVisible(False)
        
        if not self.sweep_readings:
            self.dir_hint.setText("No signal received during sweep. Try again.")
            self.compass.reset()
            return
            
        peak = max(self.sweep_readings, key=lambda x: x[1])
        peak_time = peak[0]
        peak_rssi = peak[1]
        
        angle = int((peak_time * 36) % 360)
        
        self.compass.lock_direction(angle)
        self.dir_hint.setText(f"✅ Locked! Peak signal ({peak_rssi} dBm) was at {angle}°. Face North and turn right {angle}°.")

    def open_scan_dialog(self):
        dialog = ScanDialog(self)
        if dialog.exec() == QDialog.Accepted and dialog.selected_mac:
            self.mac_input.setText(dialog.selected_mac)

    def start_bg_scan(self):
        self.worker.start_scan()

    def stop_bg_scan(self):
        self.worker.stop_scan()

    def start_bg_wifi_scan(self):
        # Run WiFi scan in a standard Python thread so it doesn't block asyncio
        t = threading.Thread(target=self.worker.scan_wifi, daemon=True)
        t.start()

    def on_device_found(self, info: dict):
        for child in self.children():
            if isinstance(child, ScanDialog) and child.isVisible():
                child.add_bt_device(info)
                break

    def on_wifi_scan_done(self, devices: list):
        for child in self.children():
            if isinstance(child, ScanDialog) and child.isVisible():
                child.add_wifi_devices(devices)
                break

    def on_scan_done(self):
        for child in self.children():
            if isinstance(child, ScanDialog) and child.isVisible():
                child.scan_bt_btn.setEnabled(True)
                break

    def on_rssi_update(self, raw_rssi: int):
        if raw_rssi is None: raw_rssi = -100
            
        self.smoothed_rssi = (self.ema_alpha * raw_rssi) + ((1 - self.ema_alpha) * self.smoothed_rssi)
        sm_rssi = int(self.smoothed_rssi)
        
        self.total_rssi += raw_rssi
        self.readings_count += 1
        avg_rssi = int(self.total_rssi / self.readings_count)
        
        if self.is_sweeping:
            elapsed = time.time() - self.sweep_start_time
            self.sweep_readings.append((elapsed, raw_rssi))
            self.sweep_progress.setValue(int((elapsed / 10.0) * 100))
            
        dist = rssi_to_distance(sm_rssi)
        self.meter.set_rssi(sm_rssi)
        self.dist_val.setText(f"~ {dist:.1f} m")
        self.avg_val.setText(f"{avg_rssi} dBm")
        self.graph.add_point(sm_rssi)
        self.audio.update_rssi(sm_rssi)

    def on_audio_toggle(self, state):
        if state == Qt.Checked and self.tracking_active:
            self.audio.start()
        else:
            self.audio.stop()

    def on_error(self, msg: str):
        print(f"BT Error: {msg}")
        self.stop_tracking()

    def closeEvent(self, event):
        self.audio.stop()
        self.worker.cleanup()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("FindPhonePro")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())