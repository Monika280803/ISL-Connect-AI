/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        indigo: { brand: '#4338CA' },
        brand: {
          indigo: '#4338CA', purple: '#7C3AED', emerald: '#047857', sky: '#E0F2FE',
          lavender: '#EDE9FE', pink: '#FDF2F8', yellow: '#FEF3C7', navy: '#172554',
          bg: '#F8FAFC', text: '#172033',
        },
      },
      fontFamily: {
        sans: ['"Segoe UI"', 'Inter', 'system-ui', '-apple-system', 'Roboto', 'Arial', 'sans-serif'],
      },
    },
  },
  plugins: [],
}
