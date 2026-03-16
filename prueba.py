import numpy as np
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output

# =========================
# 1. Configuración inicial
# =========================
num_servers = 3
num_data_points = 150
space_limit = 10

np.random.seed(42) 

# Coordenadas iniciales de los servidores
servers_init = np.round(np.random.rand(num_servers, 3) * space_limit, 2)
colors = ['red', 'green', 'blue', 'orange', 'purple', 'cyan']

# =========================
# 2. Crear app
# =========================
app = Dash(__name__)
server = app.server

# Creación de los mini-sliders
server_controls = []
for i in range(num_servers):
    controles_ejes = []
    for axis, label in enumerate(['X', 'Y', 'Z']):
        controles_ejes.append(
            html.Div([
                html.Label(f'{label}:', style={
                    'fontWeight': 'bold', 'color': '#333', 'fontSize': '13px', 
                    'display': 'inline-block', 'width': '10%', 'verticalAlign': 'middle'
                }),
                html.Div(
                    dcc.Slider(
                        id=f'server-{i}-{axis}',
                        min=0, max=space_limit, step=0.01, 
                        value=servers_init[i, axis],
                        updatemode='drag'
                    ),
                    style={'width': '85%', 'display': 'inline-block', 'verticalAlign': 'middle'}
                )
            ], style={'margin-bottom': '2px'})
        )
    
    server_controls.append(
        html.Div([
            html.H4(f'Servidor {i+1}', style={'color': colors[i], 'margin': '0px 0px 10px 0px', 'fontSize': '15px'}),
            *controles_ejes
        ], style={
            'marginBottom': '15px', 'padding': '10px', 
            'backgroundColor': '#f5f5f5', 'borderRadius': '8px',
            'border': '1px solid #ddd'
        })
    )

# =========================
# 3. Layout
# =========================
app.layout = html.Div([
    dcc.Store(id='data-store'),

    html.H1(
        "Simulación Interactiva de Asignación de Datos",
        style={'textAlign': 'center', 'fontFamily': 'Arial'}
    ),

    html.Div([
        # Simulación (izquierda)
        html.Div([
            dcc.Graph(id='graph-3d', style={'height': '80vh'})
        ], style={'width': '70%', 'display': 'inline-block'}),

        # Controles y Métricas (derecha)
        html.Div([
            # Panel de Métricas
            html.Div(id='metrics-panel', style={
                'backgroundColor': '#f9f9f9', 'padding': '15px', 
                'borderRadius': '10px', 'marginBottom': '15px',
                'border': '1px solid #ddd'
            }),

            # Botón para generar datos
            html.Button(
                "Generar Nuevos Datos Aleatorios",
                id='btn-regenerate',
                n_clicks=0,
                style={
                    'width': '100%', 'padding': '12px', 'backgroundColor': '#007bff',
                    'color': 'white', 'border': 'none', 'borderRadius': '8px',
                    'fontWeight': 'bold', 'cursor': 'pointer', 'marginBottom': '20px',
                    'fontSize': '14px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'
                }
            ),

            # Control de Vistas de Cámara
            html.Div([
                html.Label("Perspectiva de la Cámara:", style={'fontWeight': 'bold', 'fontSize': '14px', 'fontFamily': 'Arial'}),
                dcc.RadioItems(
                    id='camera-view',
                    options=[
                        {'label': ' Vista 3D Libre', 'value': '3D'},
                        {'label': ' Vista 2D Libre', 'value': 'Texto'}
                    ],
                    value='3D',
                    labelStyle={'display': 'block', 'marginTop': '5px', 'cursor': 'pointer', 'fontFamily': 'Arial', 'fontSize': '14px'}
                )
            ], style={'marginBottom': '20px', 'padding': '15px', 'backgroundColor': '#e8f4f8', 'borderRadius': '8px', 'border': '1px solid #bce8f1'}),
            
            html.H3("Posición de Servidores", style={'fontFamily': 'Arial', 'fontSize': '18px'}),
            *server_controls
        ], style={
            'width': '30%', 'display': 'inline-block', 'verticalAlign': 'top',
            'padding': '20px', 'boxSizing': 'border-box'
        })

    ], style={'display': 'flex'})

])

# =========================
# 4. Callbacks
# =========================

@app.callback(
    Output('data-store', 'data'),
    Input('btn-regenerate', 'n_clicks')
)
def generate_new_data(n_clicks):
    new_data = np.random.rand(num_data_points, 3) * space_limit
    return new_data.tolist() 


@app.callback(
    [Output('graph-3d', 'figure'),
     Output('metrics-panel', 'children')],
    [Input('camera-view', 'value'),
     Input('data-store', 'data')] + 
    [Input(f'server-{i}-{axis}', 'value') for i in range(num_servers) for axis in range(3)]
)
def update_graph(camera_view, data_points_list, *slider_values):
    if not data_points_list:
        return go.Figure(), ""

    data_points = np.array(data_points_list)
    servers = np.array(slider_values).reshape(num_servers, 3)

    # Optimización Vectorial con Broadcasting
    diff = data_points[:, np.newaxis, :] - servers[np.newaxis, :, :]
    distances = np.linalg.norm(diff, axis=2)
    assignments = np.argmin(distances, axis=1)
    
    min_distances = np.min(distances, axis=1)
    avg_distance = np.mean(min_distances)

    data_colors = [colors[assignments[i] % len(colors)] for i in range(num_data_points)]

    # ⭐ NUEVO: Crear textos personalizados para los tooltips de los datos
    hover_texts = []
    for i in range(num_data_points):
        x, y, z = data_points[i]
        srv_idx = assignments[i]
        dist = min_distances[i]
        # Damos formato HTML al tooltip
        text = (f"<b>Dato {i+1}</b><br>"
                f"Coord: ({x:.2f}, {y:.2f}, {z:.2f})<br>"
                f"Asignado a: <b>Servidor {srv_idx+1}</b><br>"
                f"Distancia: {dist:.2f} ud")
        hover_texts.append(text)

    fig = go.Figure()

    # Líneas de conexión
    line_x, line_y, line_z = [], [], []
    for i, data_pt in enumerate(data_points):
        assigned_server = servers[assignments[i]]
        line_x.extend([data_pt[0], assigned_server[0], None])
        line_y.extend([data_pt[1], assigned_server[1], None])
        line_z.extend([data_pt[2], assigned_server[2], None])

    fig.add_trace(go.Scatter3d(
        x=line_x, y=line_y, z=line_z, mode='lines',
        line=dict(color='gray', width=1, dash='dot'), opacity=0.3, hoverinfo='none'
    ))

    # Servidores
    for i, server in enumerate(servers):
        # ⭐ NUEVO: Tooltips específicos para los servidores
        srv_text = f"<b>Servidor {i+1}</b><br>Coord: ({server[0]:.2f}, {server[1]:.2f}, {server[2]:.2f})"
        fig.add_trace(go.Scatter3d(
            x=[server[0]], y=[server[1]], z=[server[2]], mode='markers+text',
            marker=dict(size=12, color=colors[i], symbol='diamond', line=dict(color='black', width=2)),
            text=[f"S{i+1}"], textposition="top center", textfont=dict(size=14, color='black'),
            hoverinfo='text', hovertext=[srv_text] # Aplicar tooltip
        ))

    # Datos
    fig.add_trace(go.Scatter3d(
        x=data_points[:, 0], y=data_points[:, 1], z=data_points[:, 2],
        mode='markers', marker=dict(size=5, color=data_colors, line=dict(color='black', width=0.5)),
        hoverinfo='text', hovertext=hover_texts # ⭐ NUEVO: Aplicar la lista de tooltips que creamos
    ))

    # Configuración de la cámara
    if camera_view == 'Texto':
        camera_dict = dict(eye=dict(x=1.9, y=0.5, z=0.7), up=dict(x=0, y=0, z=1), center=dict(x=0, y=0, z=0))
    else:
        camera_dict = dict(eye=dict(x=1.5, y=1.5, z=1.5), up=dict(x=0, y=0, z=1), center=dict(x=0, y=0, z=0))

    fig.update_layout(
        scene=dict(xaxis_title='Eje X', yaxis_title='Eje Y', zaxis_title='Eje Z', aspectmode='cube'),
        scene_camera=camera_dict, margin=dict(l=0, r=0, b=0, t=20), showlegend=False, uirevision=camera_view 
    )

    # Métricas
    unique, counts = np.unique(assignments, return_counts=True)
    load_dict = dict(zip(unique, counts))
    
    metrics_html = [
        html.H4("Rendimiento del Sistema", style={'marginTop': '0', 'fontFamily': 'Arial', 'fontSize': '16px'}),
        html.P([html.Strong("Distancia Promedio: "), f"{avg_distance:.2f} unidades"], style={'fontSize': '14px'}),
        html.Hr(style={'margin': '10px 0'}),
        html.Strong("Carga de Datos:", style={'fontSize': '14px'})
    ]
    
    for i in range(num_servers):
        count = load_dict.get(i, 0)
        metrics_html.append(html.Div(f"Servidor {i+1}: {count}", style={'color': colors[i], 'fontWeight': 'bold', 'marginTop': '3px', 'fontSize': '13px'}))

    return fig, metrics_html

# =========================
# 5. Ejecutar
# =========================
if __name__ == '__main__':
    app.run(debug=False)