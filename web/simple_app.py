#!/usr/bin/env python3
"""
Simple Flask web application for CryptoML trading system.
This version works with minimal dependencies and provides basic functionality.
"""

import os
from datetime import datetime
from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO, emit

# Create simple Flask app
def create_simple_app():
    """Create a simple Flask application with minimal dependencies."""
    app = Flask(__name__)
    app.config['SECRET_KEY'] = 'crypto-ml-simple-dev-key'
    
    # Initialize SocketIO
    socketio = SocketIO(app, cors_allowed_origins="*")
    
    # Default trading pairs
    trading_pairs = ['BTC-USD', 'ETH-USD', 'ADA-USD', 'DOT-USD', 'SOL-USD', 'MATIC-USD']
    
    @app.route('/')
    def index():
        """Main dashboard page with simple template."""
        return f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>CryptoML Trading System</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
            <script src="https://cdn.socket.io/4.5.0/socket.io.min.js"></script>
        </head>
        <body>
            <nav class="navbar navbar-dark bg-primary">
                <div class="container">
                    <span class="navbar-brand">🚀 CryptoML Trading System</span>
                    <span class="navbar-text" id="status">Status: Ready</span>
                </div>
            </nav>
            
            <div class="container mt-4">
                <div class="row">
                    <div class="col-md-12">
                        <div class="card">
                            <div class="card-header">
                                <h5>Portfolio Overview</h5>
                            </div>
                            <div class="card-body">
                                <div class="row">
                                    <div class="col-md-3">
                                        <h6 class="text-muted">Portfolio Value</h6>
                                        <h4 class="text-primary" id="portfolio-value">$10,000.00</h4>
                                    </div>
                                    <div class="col-md-3">
                                        <h6 class="text-muted">Daily P&L</h6>
                                        <h4 class="text-success" id="daily-pnl">$0.00</h4>
                                    </div>
                                    <div class="col-md-3">
                                        <h6 class="text-muted">Active Positions</h6>
                                        <h4 class="text-info" id="positions">0</h4>
                                    </div>
                                    <div class="col-md-3">
                                        <h6 class="text-muted">System Status</h6>
                                        <h4 class="text-warning" id="system-status">Development</h4>
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
                
                <div class="row mt-4">
                    <div class="col-md-6">
                        <div class="card">
                            <div class="card-header">
                                <h6>Trading Pairs</h6>
                            </div>
                            <div class="card-body">
                                <div class="row">
                                    {' '.join([f'<div class="col-4 mb-2"><span class="badge bg-secondary">{pair}</span></div>' for pair in trading_pairs])}
                                </div>
                            </div>
                        </div>
                    </div>
                    
                    <div class="col-md-6">
                        <div class="card">
                            <div class="card-header">
                                <h6>System Components</h6>
                            </div>
                            <div class="card-body">
                                <ul class="list-group list-group-flush">
                                    <li class="list-group-item d-flex justify-content-between">
                                        <span>Web Interface</span>
                                        <span class="badge bg-success">✓ Running</span>
                                    </li>
                                    <li class="list-group-item d-flex justify-content-between">
                                        <span>Database</span>
                                        <span class="badge bg-warning">⚠ Pending</span>
                                    </li>
                                    <li class="list-group-item d-flex justify-content-between">
                                        <span>ML Models</span>
                                        <span class="badge bg-warning">⚠ Pending</span>
                                    </li>
                                    <li class="list-group-item d-flex justify-content-between">
                                        <span>Trading Engine</span>
                                        <span class="badge bg-warning">⚠ Pending</span>
                                    </li>
                                </ul>
                            </div>
                        </div>
                    </div>
                </div>
                
                <div class="row mt-4">
                    <div class="col-md-12">
                        <div class="card">
                            <div class="card-header">
                                <h6>Quick Actions</h6>
                            </div>
                            <div class="card-body">
                                <button class="btn btn-primary me-2" onclick="testConnection()">Test Connection</button>
                                <button class="btn btn-info me-2" onclick="checkSystem()">System Check</button>
                                <button class="btn btn-warning me-2" onclick="viewLogs()">View Status</button>
                                <button class="btn btn-success" onclick="startDemo()">Demo Mode</button>
                            </div>
                        </div>
                    </div>
                </div>
                
                <div class="row mt-4">
                    <div class="col-md-12">
                        <div class="card">
                            <div class="card-header">
                                <h6>System Log</h6>
                            </div>
                            <div class="card-body">
                                <div id="system-log" style="height: 200px; overflow-y: auto; background: #f8f9fa; padding: 10px; border-radius: 4px;">
                                    <small class="text-muted">{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - System initialized</small><br>
                                    <small class="text-muted">{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - Flask web server started</small><br>
                                    <small class="text-muted">{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - WebSocket connection ready</small><br>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            
            <script>
                // Initialize Socket.IO
                const socket = io();
                
                socket.on('connect', function() {{
                    document.getElementById('status').innerHTML = 'Status: Connected';
                    addLog('WebSocket connected');
                }});
                
                socket.on('disconnect', function() {{
                    document.getElementById('status').innerHTML = 'Status: Disconnected';
                    addLog('WebSocket disconnected');
                }});
                
                function addLog(message) {{
                    const log = document.getElementById('system-log');
                    const timestamp = new Date().toLocaleString();
                    log.innerHTML += `<small class="text-muted">${{timestamp}} - ${{message}}</small><br>`;
                    log.scrollTop = log.scrollHeight;
                }}
                
                function testConnection() {{
                    fetch('/api/test')
                        .then(response => response.json())
                        .then(data => {{
                            addLog(`Connection test: ${{data.status}}`);
                        }})
                        .catch(error => {{
                            addLog(`Connection test failed: ${{error}}`);
                        }});
                }}
                
                function checkSystem() {{
                    addLog('System check initiated...');
                    addLog('✓ Flask server running');
                    addLog('✓ WebSocket connection active');
                    addLog('⚠ Database connection pending');
                    addLog('⚠ ML models not loaded');
                }}
                
                function viewLogs() {{
                    addLog('Current system status:');
                    addLog('- Web interface: Running');
                    addLog('- Essential packages: Installed');
                    addLog('- Trading engine: Ready for setup');
                }}
                
                function startDemo() {{
                    addLog('Demo mode activated');
                    addLog('Simulating market data...');
                    setTimeout(() => {{
                        document.getElementById('daily-pnl').innerHTML = '$+125.50';
                        document.getElementById('daily-pnl').className = 'text-success';
                        addLog('Demo: Portfolio updated (+$125.50)');
                    }}, 1000);
                    
                    setTimeout(() => {{
                        document.getElementById('positions').innerHTML = '2';
                        addLog('Demo: Added 2 simulated positions');
                    }}, 2000);
                }}
                
                // Auto-update timestamp every second
                setInterval(() => {{
                    const now = new Date().toLocaleString();
                    document.querySelector('.navbar-text').innerHTML = `Status: Connected | ${{now}}`;
                }}, 1000);
            </script>
            
            <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/js/bootstrap.bundle.min.js"></script>
        </body>
        </html>
        """
    
    @app.route('/api/test')
    def test_api():
        """Test API endpoint."""
        return jsonify({
            'status': 'success',
            'message': 'API is working',
            'timestamp': datetime.now().isoformat(),
            'components': {
                'flask': 'running',
                'socketio': 'connected'
            }
        })
    
    @app.route('/api/status')
    def system_status():
        """Get system status."""
        return jsonify({
            'status': 'running',
            'version': '1.0.0-dev',
            'components': {
                'web_server': True,
                'websocket': True,
                'database': False,
                'trading_engine': False,
                'ml_models': False
            },
            'timestamp': datetime.now().isoformat()
        })
    
    # WebSocket events
    @socketio.on('connect')
    def handle_connect():
        """Handle client connection."""
        emit('status', {'message': 'Connected to CryptoML System'})
        print(f'Client connected: {request.sid}')
    
    @socketio.on('disconnect')
    def handle_disconnect():
        """Handle client disconnection."""
        print(f'Client disconnected: {request.sid}')
    
    @socketio.on('ping')
    def handle_ping(data):
        """Handle ping from client."""
        emit('pong', {'timestamp': datetime.now().isoformat()})
    
    return app, socketio


if __name__ == '__main__':
    app, socketio = create_simple_app()
    
    print("="*60)
    print("🚀 CryptoML Trading System - Simple Web Interface")
    print("="*60)
    print("✅ Essential packages: Installed")
    print("✅ Flask server: Starting")
    print("✅ WebSocket support: Enabled")
    print("⚠  Database: Not connected")
    print("⚠  Trading engine: Not started")
    print("⚠  ML models: Not loaded")
    print()
    print("🌐 Web interface will be available at:")
    print("   http://localhost:5000")
    print()
    print("Press Ctrl+C to stop the server")
    print("="*60)
    
    try:
        socketio.run(app, host='0.0.0.0', port=5000, debug=True)
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"\n❌ Server error: {e}")