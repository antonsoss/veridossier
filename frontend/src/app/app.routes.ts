import { Routes } from '@angular/router';
import { AboutPage } from './pages/about.page';
import { AskPage } from './pages/ask.page';
import { LibraryPage } from './pages/library.page';

export const routes: Routes = [
  { path: 'library', component: LibraryPage, title: 'Library | VeriDossier' },
  { path: 'ask', component: AskPage, title: 'Ask | VeriDossier' },
  { path: 'about', component: AboutPage, title: 'About | VeriDossier' },
  { path: '', pathMatch: 'full', redirectTo: 'library' },
  { path: '**', redirectTo: 'library' },
];
