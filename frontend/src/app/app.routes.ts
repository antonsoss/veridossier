import { Routes } from '@angular/router';

export const routes: Routes = [
  {
    path: 'library',
    loadComponent: () => import('./pages/library.page').then((page) => page.LibraryPage),
    title: 'Library | VeriDossier',
  },
  {
    path: 'ask',
    loadComponent: () => import('./pages/ask.page').then((page) => page.AskPage),
    title: 'Ask | VeriDossier',
  },
  {
    path: 'compare',
    loadComponent: () => import('./pages/compare.page').then((page) => page.ComparePage),
    title: 'Compare | VeriDossier',
  },
  {
    path: 'about',
    loadComponent: () => import('./pages/about.page').then((page) => page.AboutPage),
    title: 'About | VeriDossier',
  },
  { path: '', pathMatch: 'full', redirectTo: 'library' },
  { path: '**', redirectTo: 'library' },
];
