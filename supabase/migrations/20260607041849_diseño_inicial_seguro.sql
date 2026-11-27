
-- Habilitar la extensión de UUID
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- 1. TABLA DE PERFILES
CREATE TABLE profiles (
    id UUID REFERENCES auth.users NOT NULL PRIMARY KEY,
    nombre TEXT NOT NULL,
    rol TEXT DEFAULT 'ciudadano' CHECK (rol IN ('ciudadano', 'moderador', 'admin')),
    creado_en TIMESTAMP WITH TIME ZONE DEFAULT TIMEZONE('utc'::text, NOW()) NOT NULL
);

-- 2. TABLA DE REPORTES
CREATE TABLE reportes (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    usuario_id UUID REFERENCES profiles(id) ON DELETE CASCADE NOT NULL,
    titulo TEXT NOT NULL,
    descripcion TEXT NOT NULL,
    latitud NUMERIC(9,6) NOT NULL,
    longitud NUMERIC(9,6) NOT NULL,
    estado TEXT DEFAULT 'pendiente' CHECK (estado IN ('pendiente', 'en_progreso', 'resuelto', 'rechazado')),
    creado_en TIMESTAMP WITH TIME ZONE DEFAULT TIMEZONE('utc'::text, NOW()) NOT NULL
);

-- 3. TABLA DE EVIDENCIAS
CREATE TABLE evidencias (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    reporte_id UUID REFERENCES reportes(id) ON DELETE CASCADE NOT NULL,
    url_imagen TEXT NOT NULL,
    creado_en TIMESTAMP WITH TIME ZONE DEFAULT TIMEZONE('utc'::text, NOW()) NOT NULL
);

-- ACTIVAR SEGURIDAD RLS EN TODAS LAS TABLAS
ALTER TABLE profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE reportes ENABLE ROW LEVEL SECURITY;
ALTER TABLE evidencias ENABLE ROW LEVEL SECURITY;

-- POLÍTICAS PARA LA TABLA 'REPORTES'
-- Regla 1: Un ciudadano ve lo suyo, el admin/moderador ve TODO
CREATE POLICY "Permitir lectura según rol" 
ON reportes 
FOR SELECT 
USING (
    auth.uid() = usuario_id 
    OR 
    EXISTS (
        SELECT 1 FROM profiles 
        WHERE profiles.id = auth.uid() AND profiles.rol IN ('moderador', 'admin')
    )
);

-- Regla 2: Solo el usuario autenticado puede crear sus propios reportes
CREATE POLICY "Usuarios pueden crear sus propios reportes" 
ON reportes 
FOR INSERT 
WITH CHECK (auth.uid() = usuario_id);

-- Regla 3: Solo los moderadores o admins pueden actualizar el estado de los reportes
CREATE POLICY "Solo staff puede actualizar reportes" 
ON reportes 
FOR UPDATE 
USING (
    EXISTS (
        SELECT 1 FROM profiles 
        WHERE profiles.id = auth.uid() AND profiles.rol IN ('moderador', 'admin')
    )
);

